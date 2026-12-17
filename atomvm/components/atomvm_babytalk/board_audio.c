// BabyTalk's built-in audio driver (board_audio.h), configured at run time
// (board_audio_config.h): any board made of these parts, on any pins --
//   ES7210   4-channel mic ADC                            I2C + I2S in
//   ES8311   mono codec: DAC for the speaker, and/or ADC for a mic
//   ES8388   stereo codec: its DAC for the speaker, its ADC for a mic; only the DAC is driven
//            here (the ES8388's ADC and line inputs stay powered down: a board that pairs it
//            with an ES7210 mic -- the M5Stack Tab5 -- takes its mic from the ES7210)
//   a speaker amp enable (NS4150B and the like) on a GPIO or an IO expander (CH32V003,
//   PCA9555/TCA9555/XL9555, PI4IOE5V6408), and optionally an audio power rail switched the
//   same way
// Presets: the Waveshare ESP32-S3-CAM (ES7210 mics, ES8311 speaker, a CH32V003 switches the
// rail and the amp; docs/BOARD_WAVESHARE_S3_CAM.md), the Waveshare ESP32-P4-WIFI6 (one
// ES8311 for mic and speaker, amp on GPIO 53; docs/BOARD_WAVESHARE_P4_WIFI6.md), the
// LilyGO T-LoRa Pager (one ES8311 for mic and speaker, NS4150B amp on pin 1 of the XL9555
// that also switches the board's other rails; pins from LilyGO's pins_arduino.h) and the
// M5Stack Tab5 (ES7210 mics, ES8388 speaker, amp on a PI4IOE5V6408 pin).
//
// The ESP is always the I2S master at MCLK = 256 x Fs, so the codecs' dividers are one fixed
// row of Espressif's tables for every rate; the mic and the speaker take turns on one I2S port.
// I2S runs STEREO both ways (MONO garbles these codecs); the mic is one slot of it.
//
// ES7210 and ES8311 register sequences derived from Espressif's es7210 and es8311 drivers
// (github.com/espressif/esp-bsp, components/es7210, es8311) and esp_codec_dev's es8311 (open +
// start in BOTH mode), Copyright Espressif Systems (Shanghai) CO LTD, Apache-2.0
// (licenses/Apache-2.0.txt); rewritten in C for one fixed configuration each. The ES8388's DAC
// sequence follows the ES8388 user guide's "start up playing" order and ESPHome's es8388
// component (github.com/esphome/esphome), which the register numbers below match.
//
// The I2C bus and the IO expanders (the top of the file) are board-independent: a
// custom-board build (CONFIG_BABYTALK_BOARD_CUSTOM, an audio driver of its own) compiles
// them too, and board_audio_pin_set drives a pin the same there.
#include <sdkconfig.h>

#include "board_audio.h"
#include "board_audio_config.h"

#include <string.h>

#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "driver/i2s_std.h"
#include "esp_attr.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

#define TAG "board_audio"

#define MIC_RATE 16000
#define WARMUP_FRAMES (MIC_RATE / 5)  // 200 ms

// ------------------------------------------------------------------------------ I2C
// One bus, shared by the audio board (audio_task) and any expander an app accesses from a
// scheduler thread (board_audio_pin_set/pins_get/pin_get). i2c_lock serializes bus
// setup/teardown, s_dev[], the write-only CH32V003 shadow, and multi-register
// read-modify-write sequences. The mutex is created once at startup (a constructor, before
// the scheduler runs), since creating one from inside a critical section is against
// ESP-IDF's rules.
static StaticSemaphore_t s_i2c_buf;
static SemaphoreHandle_t s_i2c_lock;

static void __attribute__((constructor)) i2c_lock_init(void)
{
    s_i2c_lock = xSemaphoreCreateMutexStatic(&s_i2c_buf);
}

static void i2c_lock(void) { xSemaphoreTake(s_i2c_lock, portMAX_DELAY); }
static void i2c_unlock(void) { xSemaphoreGive(s_i2c_lock); }

static i2c_master_bus_handle_t s_bus;
static bool s_own_bus;  // we created it (else someone else's, shared: never deleted)
static int s_port = -1, s_sda = -1, s_scl = -1;
static int32_t s_hz = 100000;  // the bus's clock, for every device added to it
static struct {
    uint8_t addr;
    i2c_master_dev_handle_t h;
} s_dev[8];
static int s_ndev;

static bool pin_ok(int p, bool out) { return out ? GPIO_IS_VALID_OUTPUT_GPIO(p) : GPIO_IS_VALID_GPIO(p); }
static bool addr_ok(int a) { return a >= 0x08 && a <= 0x77; }

// a switch's kind, address and pin: a valid combination (the amp/rail checks use it too)
static bool ctl_ok(const board_audio_ctl_t *c)
{
    switch (c->kind) {
    case BA_CTL_NONE: return true;
    case BA_CTL_GPIO: return pin_ok(c->pin, true);
    case BA_CTL_CH32V003: return addr_ok(c->addr) && c->pin >= 0 && c->pin < 8;
    case BA_CTL_PCA9555: return addr_ok(c->addr) && c->pin >= 0 && c->pin < 16;
    case BA_CTL_PI4IOE5V6408: return addr_ok(c->addr) && c->pin >= 0 && c->pin < 8;
    default: return false;
    }
}

// The bus, once. Whoever asks first sets its pins: the audio board at bring-up, or a board's
// own expander pin (board_audio_pin_set) ahead of it. An I2C port something else already
// opened (a camera's SCCB, a display, the app) is shared instead.
static int bus_up(int port, int sda, int scl, int hz)
{
    if (s_bus) {
        if (port != s_port || (s_own_bus && (sda != s_sda || scl != s_scl)) || hz != s_hz) {
            ESP_LOGW(TAG,
                     "I2C bus already open on port %d (SDA %d, SCL %d, %d Hz); ignoring request for port %d (SDA %d, SCL %d, %d Hz)",
                     s_port, s_sda, s_scl, (int) s_hz, port, sda, scl, hz);
        }
        return 0;
    }
    if (i2c_master_get_bus_handle(port, &s_bus) == ESP_OK) {
        s_own_bus = false;
        s_port = port;
        s_hz = hz;
        return 0;
    }
    const i2c_master_bus_config_t bc = {
        .i2c_port = port, .sda_io_num = sda, .scl_io_num = scl,
        .clk_source = I2C_CLK_SRC_DEFAULT, .glitch_ignore_cnt = 7,
        .flags = {.enable_internal_pullup = true},
    };
    if (i2c_new_master_bus(&bc, &s_bus) != ESP_OK) {
        s_bus = NULL;
        return -1;
    }
    s_own_bus = true;
    s_port = port;
    s_sda = sda;
    s_scl = scl;
    s_hz = hz;
    return 0;
}

static i2c_master_dev_handle_t dev(uint8_t addr)
{
    if (!s_bus) return NULL;
    for (int i = 0; i < s_ndev; i++)
        if (s_dev[i].addr == addr) return s_dev[i].h;
    if (s_ndev == 8) return NULL;
    i2c_device_config_t dc = {.dev_addr_length = I2C_ADDR_BIT_LEN_7, .device_address = addr,
                              .scl_speed_hz = (uint32_t) s_hz};
    i2c_master_dev_handle_t h;
    if (i2c_master_bus_add_device(s_bus, &dc, &h) != ESP_OK) return NULL;
    s_dev[s_ndev].addr = addr;
    s_dev[s_ndev++].h = h;
    return h;
}

static int wr(i2c_master_dev_handle_t d, uint8_t reg, uint8_t val)
{
    uint8_t b[2] = {reg, val};
    return d && i2c_master_transmit(d, b, 2, 100) == ESP_OK ? 0 : -1;
}

static int rd(i2c_master_dev_handle_t d, uint8_t reg, uint8_t *val)
{
    return d && i2c_master_transmit_receive(d, &reg, 1, val, 1, 100) == ESP_OK ? 0 : -1;
}

// ------------------------------------------------------------------------------ switches
// The CH32V003's output register (0x03) is write-only and takes all eight pins at once: keep
// a shadow per expander.
static struct {
    uint8_t addr, out;
    bool used;
} s_ch[2];

static int ch_slot(uint8_t addr)
{
    for (int i = 0; i < 2; i++)
        if (s_ch[i].used && s_ch[i].addr == addr) return i;
    return -1;
}

// The PI4IOE5V6408's direction (0x03, 1 = output), output (0x05) and output Hi-Z (0x07,
// 1 = high-Z) registers are all read/write. Read-modify-write only the requested pin's bits so
// every other pin keeps its direction, Hi-Z state and level -- including pins set by another
// driver or before a warm reboot (the M5Stack Tab5's expander at 0x43 also holds LCD, touch
// and camera resets; 0x44 switches the USB rail, charge enable and power-off pulse). Any of
// the eight pins can be driven: an amp, a rail, or a co-processor's (board_audio_pin_set).
static int pi_set(uint8_t addr, int pin, bool level)
{
    if (pin < 0 || pin > 7) return -1;
    i2c_master_dev_handle_t d = dev(addr);
    if (!d) return -1;
    const uint8_t bit = (uint8_t) (1 << pin);
    uint8_t out, hiz, dir;
    if (rd(d, 0x05, &out) || rd(d, 0x07, &hiz) || rd(d, 0x03, &dir)) return -1;
    out = level ? (uint8_t) (out | bit) : (uint8_t) (out & (uint8_t) ~bit);
    // Write the output latch before clearing Hi-Z / setting direction: no glitch on transition
    if (wr(d, 0x05, out)) return -1;
    if ((hiz & bit) && wr(d, 0x07, (uint8_t) (hiz & (uint8_t) ~bit))) return -1;
    if (!(dir & bit) && wr(d, 0x03, (uint8_t) (dir | bit))) return -1;
    return 0;
}

// Set a pin of the Waveshare CH32V003 expander (a write-only latch: no per-pin direction --
// first use makes all eight pins outputs, all low)
static int ch_set(uint8_t addr, int pin, bool level)
{
    i2c_master_dev_handle_t d = dev(addr);
    int i = ch_slot(addr);
    if (i < 0) {  // first use: all eight pins outputs, all low
        i = s_ch[0].used ? 1 : 0;
        if (s_ch[i].used || wr(d, 0x02, 0xFF)) return -1;
        s_ch[i].used = true;
        s_ch[i].addr = addr;
        s_ch[i].out = 0;
    }
    uint8_t v = level ? (s_ch[i].out | (1 << pin)) : (s_ch[i].out & ~(1 << pin));
    if (wr(d, 0x03, v)) return -1;
    s_ch[i].out = v;
    return 0;
}

// Set a pin of a PCA9555 / TCA9555 / XL9555 (16 pins: output registers 0x02/0x03, direction
// 0x06/0x07, a direction bit 0 = output); `setup` the first time (its direction)
static int pca_set(uint8_t addr, int pin, bool level, bool setup)
{
    i2c_master_dev_handle_t d = dev(addr);
    const uint8_t port = pin >> 3, bit = 1 << (pin & 7);
    uint8_t v;
    if (rd(d, 0x02 + port, &v) || wr(d, 0x02 + port, level ? (v | bit) : (v & ~bit))) return -1;
    if (setup && (rd(d, 0x06 + port, &v) || wr(d, 0x06 + port, v & ~bit))) return -1;
    return 0;
}

// Drive one pin of an IO expander without an audio configuration of it: any pin, of any
// expander of the kinds the amp/rail switches take. Brings the I2C bus up if the audio board
// hasn't (the first caller's pins win). `kind` is a BA_CTL_* expander kind; the pin range is
// the kind's. 0, else -1 (I2C bus/device failure), -2 (nothing answered) or -4 (invalid
// argument: port, pins, speed, kind, address, pin or level).
int board_audio_pin_set(int i2c_port, int sda, int scl, int hz, int kind, uint8_t addr, int pin,
                        int level)
{
    if (i2c_port < 0 || i2c_port >= SOC_I2C_NUM) return -4;
    if (!pin_ok(sda, true) || !pin_ok(scl, true)) return -4;
    if (hz < 10000 || hz > 1000000) return -4;
    const board_audio_ctl_t ctl = {.kind = (int8_t) kind, .addr = addr, .pin = (int8_t) pin,
                                   .active_low = 0};
    if (!ctl_ok(&ctl) || kind == BA_CTL_NONE || kind == BA_CTL_GPIO) return -4;
    if (level != 0 && level != 1) return -4;
    i2c_lock();
    int r = -1;
    if (!bus_up(i2c_port, sda, scl, hz)) {
        switch (kind) {
        case BA_CTL_CH32V003:     r = ch_set(addr, pin, level != 0) ? -2 : 0; break;
        case BA_CTL_PCA9555:      r = pca_set(addr, pin, level != 0, true) ? -2 : 0; break;
        case BA_CTL_PI4IOE5V6408: r = pi_set(addr, pin, level != 0) ? -2 : 0; break;
        }
    }
    i2c_unlock();
    return r;
}

// Read an expander's pins' levels. The PCA9555 answers every pin's actual level from its input
// ports (0x00/0x01). The PI4IOE5V6408's input status register (0x0F) reads input pins (output
// pins read 0 there), so driven output pins come from its direction (0x03), output (0x05) and
// Hi-Z (0x07) registers; an output pin left high-impedance is unknown. The write-only CH32V003
// answers from the driver's output shadow. *levels bit i is pin i, *known bit i says that bit
// means something. Reads configure nothing.
static int pins_read(int kind, uint8_t addr, uint16_t *levels, uint16_t *known)
{
    if (!addr_ok(addr)) return -1;
    switch (kind) {
    case BA_CTL_PI4IOE5V6408: {
        i2c_master_dev_handle_t d = dev(addr);
        uint8_t in, dir, out, hiz;
        if (!d) return -1;
        if (rd(d, 0x0F, &in) || rd(d, 0x03, &dir) || rd(d, 0x05, &out) || rd(d, 0x07, &hiz))
            return -2;
        // 0x0F holds the incoming logic levels of input pins (output pins read 0 there).
        // Actively driven output pins (dir = 1, hiz = 0) take their level from the output
        // register (0x05); a pin configured as output while high-impedance (dir = 1, hiz = 1)
        // is neither driven nor read by 0x0F, so its level is unknown.
        const uint8_t driven = (uint8_t) (dir & (uint8_t) ~hiz);
        const uint8_t floating_out = (uint8_t) (dir & hiz);
        *levels = (uint16_t) ((in & (uint8_t) ~dir) | (out & driven));
        *known = (uint16_t) (0xFF & (uint8_t) ~floating_out);
        return 0;
    }
    case BA_CTL_PCA9555: {
        i2c_master_dev_handle_t d = dev(addr);
        uint8_t lo, hi;
        if (!d) return -1;
        if (rd(d, 0x00, &lo) || rd(d, 0x01, &hi)) return -2;
        *levels = (uint16_t) (lo | (hi << 8));
        *known = 0xFFFF;
        return 0;
    }
    case BA_CTL_CH32V003: {
        const int i = ch_slot(addr);
        *levels = i < 0 ? 0 : s_ch[i].out;
        *known = i < 0 ? 0 : 0xFF;
        return 0;
    }
    default:
        return -1;
    }
}

// The state of every pin of an expander (board_audio.h)
int board_audio_pins_get(int kind, uint8_t addr, uint16_t *levels, uint16_t *known)
{
    i2c_lock();
    const int r = pins_read(kind, addr, levels, known);
    i2c_unlock();
    return r;
}

// The state of one pin (board_audio.h)
int board_audio_pin_get(int kind, uint8_t addr, int pin, int *level)
{
    if (kind != BA_CTL_CH32V003 && kind != BA_CTL_PCA9555 && kind != BA_CTL_PI4IOE5V6408)
        return -1;
    if (pin < 0 || pin >= (kind == BA_CTL_PCA9555 ? 16 : 8)) return -1;
    uint16_t levels, known;
    i2c_lock();
    const int r = pins_read(kind, addr, &levels, &known);
    i2c_unlock();
    if (r) return r;
    if (!(known & (1 << pin))) return -3;  // the chip answers no read on this pin: unknown
    *level = (int) ((levels >> pin) & 1);
    return 0;
}

#ifndef CONFIG_BABYTALK_BOARD_CUSTOM

// ------------------------------------------------------------------------------ presets
#define WAVESHARE_S3_CAM {                                                          \
    .i2c_port = 0, .sda = 8, .scl = 7, .i2c_hz = 100000,                            \
    .i2s_port = 0, .mclk = 10, .bclk = 11, .ws = 12, .dout = 14, .din = 13,         \
    .mic = BA_CODEC_ES7210, .mic_addr = 0x40, .mic_gain = -1, .mic_slot = 0,        \
    .spk = BA_CODEC_ES8311, .spk_addr = 0x18,                                       \
    .amp = {BA_CTL_CH32V003, 0x24, 4, 0}, .power = {BA_CTL_CH32V003, 0x24, 6, 0}}
#define WAVESHARE_P4_WIFI6 {                                                        \
    .i2c_port = 0, .sda = 7, .scl = 8, .i2c_hz = 100000,                            \
    .i2s_port = 0, .mclk = 13, .bclk = 12, .ws = 10, .dout = 9, .din = 11,          \
    .mic = BA_CODEC_ES8311, .mic_addr = 0x18, .mic_gain = -1, .mic_slot = 0,        \
    .spk = BA_CODEC_ES8311, .spk_addr = 0x18,                                       \
    .amp = {BA_CTL_GPIO, 0, 53, 0}, .power = {BA_CTL_NONE, 0, -1, 0}}
#define LILYGO_T_LORA_PAGER {                                                       \
    .i2c_port = 0, .sda = 3, .scl = 2, .i2c_hz = 100000,                            \
    .i2s_port = 0, .mclk = 10, .bclk = 11, .ws = 18, .dout = 45, .din = 17,         \
    .mic = BA_CODEC_ES8311, .mic_addr = 0x18, .mic_gain = -1, .mic_slot = 0,        \
    .spk = BA_CODEC_ES8311, .spk_addr = 0x18,                                       \
    .amp = {BA_CTL_PCA9555, 0x20, 1, 0}, .power = {BA_CTL_NONE, 0, -1, 0}}

// The M5Stack Tab5 (ESP32-P4 + an on-board C6 for WiFi): an ES7210 for the microphone array and
// an ES8388 for playback, with the amp on a PI4IOE5V6408 pin. (The C6's SDIO pins are a
// separate, build-time setting: the esp32p4_*_tab5 targets, sdkconfig.babytalk.tab5.)
#define M5STACK_TAB5 {                                                              \
    .i2c_port = 0, .sda = 31, .scl = 32, .i2c_hz = 100000,                          \
    .i2s_port = 0, .mclk = 30, .bclk = 27, .ws = 29, .dout = 26, .din = 28,         \
    .mic = BA_CODEC_ES7210, .mic_addr = 0x40, .mic_gain = -1, .mic_slot = 0,        \
    .spk = BA_CODEC_ES8388, .spk_addr = 0x10,                                       \
    .amp = {BA_CTL_PI4IOE5V6408, 0x43, 1, 0}, .power = {BA_CTL_NONE, 0, -1, 0}}

const board_audio_preset_t board_audio_presets[] = {
    {"\x10" "waveshare_s3_cam", WAVESHARE_S3_CAM},
    {"\x12" "waveshare_p4_wifi6", WAVESHARE_P4_WIFI6},
    {"\x13" "lilygo_t_lora_pager", LILYGO_T_LORA_PAGER},
    {"\x0c" "m5stack_tab5", M5STACK_TAB5},
};
const int board_audio_n_presets = sizeof(board_audio_presets) / sizeof(board_audio_presets[0]);

// until the app configures another: the firmware's default board (Kconfig)
#if defined(CONFIG_BABYTALK_BOARD_WAVESHARE_P4_WIFI6)
static board_audio_config_t s_cfg = WAVESHARE_P4_WIFI6;
#elif defined(CONFIG_BABYTALK_BOARD_LILYGO_T_LORA_PAGER)
static board_audio_config_t s_cfg = LILYGO_T_LORA_PAGER;
#elif defined(CONFIG_BABYTALK_BOARD_M5STACK_TAB5)
static board_audio_config_t s_cfg = M5STACK_TAB5;
#else
static board_audio_config_t s_cfg = WAVESHARE_S3_CAM;
#endif

const board_audio_config_t *board_audio_config(void) { return &s_cfg; }

// ------------------------------------------------------------------------------ checking
// The audio configuration's (the expander checks are up with the expanders)
static bool pin_opt(int p, bool out) { return p == -1 || pin_ok(p, out); }

// field numbers: positions in babytalk.erl's tuple (1-based)
int board_audio_check(const board_audio_config_t *c)
{
    const bool mic = c->mic != BA_CODEC_NONE, spk = c->spk != BA_CODEC_NONE;
    if (c->i2c_port < 0 || c->i2c_port >= SOC_I2C_NUM) return 1;
    if (!pin_ok(c->sda, true)) return 2;
    if (!pin_ok(c->scl, true)) return 3;
    if (c->i2c_hz < 10000 || c->i2c_hz > 1000000) return 4;
    if (c->i2s_port < 0 || c->i2s_port >= SOC_I2S_NUM) return 5;
    if (!pin_opt(c->mclk, true)) return 6;
    if (!pin_ok(c->bclk, true)) return 7;
    if (!pin_ok(c->ws, true)) return 8;
    if (spk ? !pin_ok(c->dout, true) : !pin_opt(c->dout, true)) return 9;
    if (mic ? !pin_ok(c->din, false) : !pin_opt(c->din, false)) return 10;
    if (c->mic < BA_CODEC_NONE || c->mic > BA_CODEC_ES8311) return 11;  // the ES8388's ADC is not set up
    if (mic && !addr_ok(c->mic_addr)) return 12;
    if (c->mic_gain < -1 || c->mic_gain > (c->mic == BA_CODEC_ES7210 ? 14 : 7)) return 13;
    if (c->mic_slot != 0 && c->mic_slot != 1) return 14;
    if (c->spk != BA_CODEC_NONE && c->spk != BA_CODEC_ES8311 && c->spk != BA_CODEC_ES8388) return 15;
    if (spk && !addr_ok(c->spk_addr)) return 16;
    if (!ctl_ok(&c->amp)) return 17;
    if (!ctl_ok(&c->power)) return 21;
    return 0;
}

// ------------------------------------------------------------------------------ switches
// The board's own amp and rail (the expanders themselves are up top, shared with
// board_audio_pin_set). Set a switch on or off; `setup` the first time (the pin's direction)
static int ctl_set(const board_audio_ctl_t *c, bool on, bool setup)
{
    const bool level = on != (c->active_low != 0);
    switch (c->kind) {
    case BA_CTL_GPIO:
        if (setup) {
            const gpio_config_t g = {.pin_bit_mask = 1ULL << c->pin, .mode = GPIO_MODE_OUTPUT};
            if (gpio_config(&g) != ESP_OK) return -1;
        }
        return gpio_set_level(c->pin, level) == ESP_OK ? 0 : -1;
    case BA_CTL_CH32V003:
        return ch_set(c->addr, c->pin, level);
    case BA_CTL_PCA9555:
        return pca_set(c->addr, c->pin, level, setup);
    case BA_CTL_PI4IOE5V6408:  // any of its eight pins (pi_set)
        return pi_set(c->addr, c->pin, level);
    default:
        return 0;
    }
}

// ------------------------------------------------------------------------------ codecs
static int es7210_init(i2c_master_dev_handle_t d, int gain)
{
    if (gain < 0) gain = 14;  // the Waveshare S3-CAM's default: as the field recordings
    static const uint8_t seq1[][2] = {
        {0x00, 0xFF}, {0x00, 0x32},              // soft reset
        {0x09, 0x30}, {0x0A, 0x30},              // power-up timing
        {0x23, 0x2A}, {0x22, 0x0A},              // ADC12 HPF
        {0x21, 0x2A}, {0x20, 0x0A},              // ADC34 HPF
        {0x11, 0x60}, {0x12, 0x00},              // I2S, 16-bit, no TDM
        {0x40, 0xC3},                            // analog power + VMID
        {0x41, 0x70}, {0x42, 0x70},              // mic bias 2.87V
    };
    static const uint8_t seq2[][2] = {
        {0x47, 0x08}, {0x48, 0x08}, {0x49, 0x08}, {0x4A, 0x08},   // mic front-ends on
        {0x07, 0x20},                            // OSR
        {0x02, 0x01 | (1 << 6) | (1 << 7)},      // adc_div=1, doubler, dll
        {0x04, 0x01}, {0x05, 0x00},              // LRCK div = 256 (MCLK/Fs)
        {0x06, 0x04},                            // DLL down, rest up
        {0x4B, 0x0F}, {0x4C, 0x0F},
        {0x00, 0x71}, {0x00, 0x41},              // enable
    };
    for (size_t i = 0; i < sizeof(seq1) / 2; i++)
        if (wr(d, seq1[i][0], seq1[i][1])) return -1;
    for (uint8_t r = 0x43; r <= 0x46; r++)       // PGA gain, all four channels
        if (wr(d, r, (uint8_t) gain | 0x10)) return -1;
    for (size_t i = 0; i < sizeof(seq2) / 2; i++)
        if (wr(d, seq2[i][0], seq2[i][1])) return -1;
    return 0;
}

// ES8311 as the speaker's DAC only, 16-bit I2S slave
static int es8311_dac_init(i2c_master_dev_handle_t d)
{
    uint8_t v;
    if (wr(d, 0x00, 0x1F)) return -1;            // reset
    vTaskDelay(pdMS_TO_TICKS(20));
    if (wr(d, 0x00, 0x00) || wr(d, 0x00, 0x80)) return -1;   // power on
    if (wr(d, 0x01, 0x3F)) return -1;            // clocks from MCLK, all on
    if (rd(d, 0x02, &v) || wr(d, 0x02, v & 0x07)) return -1;  // pre_div 1, pre_multi 0
    if (wr(d, 0x03, 0x10) || wr(d, 0x04, 0x10) || wr(d, 0x05, 0x00)) return -1;  // OSR, dividers
    if (rd(d, 0x06, &v) || wr(d, 0x06, (v & 0xE0) | 0x03)) return -1;  // bclk_div 4
    if (rd(d, 0x07, &v) || wr(d, 0x07, v & 0xC0) || wr(d, 0x08, 0xFF)) return -1;  // LRCK 256
    if (rd(d, 0x00, &v) || wr(d, 0x00, v & 0xBF)) return -1;  // slave
    if (wr(d, 0x09, 0x0C) || wr(d, 0x0A, 0x0C)) return -1;    // SDP in/out: I2S 16-bit
    static const uint8_t up[][2] = {{0x0D, 0x01}, {0x0E, 0x02}, {0x12, 0x00}, {0x13, 0x10},
                                    {0x1C, 0x6A}, {0x37, 0x08}};  // analog, DAC, output driver
    for (size_t i = 0; i < sizeof(up) / 2; i++)
        if (wr(d, up[i][0], up[i][1])) return -1;
    return 0;
}

// ES8311 for both directions: ADC (analog mic on MIC1P/N) and DAC, 16-bit I2S slave
static int es8311_both_init(i2c_master_dev_handle_t d, int gain)
{
    if (gain < 0) gain = 4;  // ADC digital gain step (6 dB each): 24 dB
    uint8_t v;
    // the first write after power-up sometimes fails (Espressif's note): write twice
    wr(d, 0x44, 0x08);
    if (wr(d, 0x44, 0x08)) return -1;                            // I2C noise immunity; ADC on both slots
    if (wr(d, 0x01, 0x30) || wr(d, 0x02, 0x00) || wr(d, 0x03, 0x10) || wr(d, 0x16, 0x20 | gain)
        || wr(d, 0x04, 0x10) || wr(d, 0x05, 0x00) || wr(d, 0x0B, 0x00) || wr(d, 0x0C, 0x00)
        || wr(d, 0x10, 0x1F) || wr(d, 0x11, 0x7F) || wr(d, 0x00, 0x80)) return -1;
    if (rd(d, 0x00, &v) || wr(d, 0x00, v & 0xBF)) return -1;     // slave
    if (wr(d, 0x01, 0x3F)) return -1;                            // clocks from MCLK, all on
    // MCLK = 256 x Fs: pre_div 1, pre_multi 1, adc/dac_div 1, OSR 0x10, LRCK 256, BCLK / 4
    if (rd(d, 0x02, &v) || wr(d, 0x02, v & 0x07)) return -1;
    if (wr(d, 0x05, 0x00)) return -1;
    if (rd(d, 0x03, &v) || wr(d, 0x03, (v & 0x80) | 0x10)) return -1;
    if (rd(d, 0x04, &v) || wr(d, 0x04, (v & 0x80) | 0x10)) return -1;
    if (rd(d, 0x07, &v) || wr(d, 0x07, v & 0xC0) || wr(d, 0x08, 0xFF)) return -1;
    if (rd(d, 0x06, &v) || wr(d, 0x06, (v & 0xE0) | 0x03)) return -1;
    if (wr(d, 0x13, 0x10) || wr(d, 0x1B, 0x0A) || wr(d, 0x1C, 0x6A)) return -1;  // ADC HPF / EQ bypass
    if (wr(d, 0x09, 0x0C) || wr(d, 0x0A, 0x0C)) return -1;       // SDP in/out: I2S 16-bit, on
    if (wr(d, 0x17, 0xBF) || wr(d, 0x0E, 0x02) || wr(d, 0x12, 0x00) || wr(d, 0x14, 0x1A)  // ADC vol, PGA, DAC up, mic in
        || wr(d, 0x0D, 0x01) || wr(d, 0x15, 0x40) || wr(d, 0x37, 0x08) || wr(d, 0x45, 0x00)) return -1;
    if (rd(d, 0xFD, &v) || v != 0x83) ESP_LOGW(TAG, "ES8311 id 0x%02x (expected 0x83)", v);
    return 0;
}

// ES8388 as the speaker's DAC only: stereo, though a board wires one channel to its amp; 16-bit
// I2S slave, MCLK = 256 x Fs. The ES8388's ADC and line inputs are left powered down (the board
// this supports, the M5Stack Tab5, has an ES7210 for its microphones). Register order from the
// ES8388 user guide's "start up playing" sequence, as ESPHome's es8388 component does it.
static int es8388_dac_init(i2c_master_dev_handle_t d)
{
    uint8_t v;
    if (rd(d, 0x19, &v) || wr(d, 0x19, v | 0x04)) return -1;  // DAC Control 3: mute while setting up
    static const uint8_t seq[][2] = {
        {0x08, 0x00},                // Chip Control: 0 = I2S slave (MCLK in, the P4 is master)
        {0x01, 0x50},                // Chip Control 2: power up the analog block and i bias
        {0x02, 0x00},                // Chip power management: normal, power up all
        {0x00, 0x12},                // Chip Control 1: internal reference up, play mode
        {0x03, 0xFF},                // ADC power: the ADC and line inputs stay off
        {0x17, 0x18},                // DAC Control 1: I2S, 16-bit
        {0x18, 0x02},                // DAC Control 2: MCLK / LRCK = 256
        {0x26, 0x00},                // DAC Control 16: LIN1 / RIN1 to the mixers
        {0x27, 0x90},                // DAC Control 17: left DAC -> left mixer, 0 dB
        {0x2A, 0x90},                // DAC Control 20: right DAC -> right mixer, 0 dB
        {0x2B, 0x80},                // DAC Control 21: the ADC and DAC share the LRCK
        {0x2D, 0x00},                // DAC Control 23: VROI, 1.5k to the analog outputs
        {0x1A, 0x00}, {0x1B, 0x00},  // DAC digital volume L / R: 0 dB
        {0x2E, 0x1E}, {0x2F, 0x1E},  // LOUT1 / ROUT1 volume: 0 dB
        {0x30, 0x1E}, {0x31, 0x1E},  // LOUT2 / ROUT2 volume: 0 dB (the other output pair)
    };
    for (size_t i = 0; i < sizeof(seq) / 2; i++)
        if (wr(d, seq[i][0], seq[i][1])) return -1;
    if (wr(d, 0x04, 0x3C)) return -1;  // DAC power: both DACs up, LOUT1/ROUT1 + LOUT2/ROUT2 on
    if (wr(d, 0x02, 0xF0)) return -1;  // start the state machine
    vTaskDelay(pdMS_TO_TICKS(1));
    if (wr(d, 0x02, 0x00)) return -1;
    // unmute: DACSMUTE (0x19 bit 2) clear, and the unmute-with-fade bit (bit 5, part of the
    // DAC's running state -- ESPHome's driver unmutes by writing it) set: an older firmware
    // may have cleared it (an absolute write to 0x19 takes the whole register down)
    if (rd(d, 0x19, &v) || wr(d, 0x19, (uint8_t) ((v | 0x20) & (uint8_t) ~0x04))) return -1;
    return 0;
}

// The ES8388's analog output volume register (0x00 = -45 dB, 0x1E = 0 dB, 0x21 = +4.5 dB, in
// 1.5 dB steps) for BabyTalk's 0..100, where 75 keeps its "0 dB" (as the ES8311's DAC at 75):
// one ES8388 step every three units. *mute is DACSMUTE (DAC Control 3, 0x19, bit 2) to
// assert at volume 0: the register's floor (-45 dB) is still audible.
static uint8_t es8388_out_volume(int volume, uint8_t *mute)
{
    *mute = volume == 0;
    int v = 0x1E + (volume - 75) / 3;
    return (uint8_t) (v < 0 ? 0 : (v > 0x21 ? 0x21 : v));
}

// ------------------------------------------------------------------------------ bring-up
// Negative on failure: -1 the I2C bus, -2 the power rail or amp switch, -3 the mic's codec,
// -4 the speaker's codec
static int s_ready;              // board_audio_init has brought the board up
static i2s_chan_handle_t s_rx;   // the capture channel, between rx_start and rx_stop

static int init_locked(const board_audio_config_t *c, int mic_gain)
{
    if (bus_up(c->i2c_port, c->sda, c->scl, c->i2c_hz)) return -1;
    // the rail up and the amp off (the amp only once I2S is streaming: no turn-on pop)
    const bool rail = c->power.kind != BA_CTL_NONE;
    if (rail && ctl_set(&c->power, true, true)) return -2;
    if (c->amp.kind != BA_CTL_NONE && ctl_set(&c->amp, false, true)) return -2;
    if (rail) vTaskDelay(pdMS_TO_TICKS(50));

    bool spk_done = false;
    if (c->mic == BA_CODEC_ES7210) {
        if (es7210_init(dev(c->mic_addr), mic_gain)) return -3;
    } else if (c->mic == BA_CODEC_ES8311) {
        if (es8311_both_init(dev(c->mic_addr), mic_gain)) return -3;
        spk_done = c->spk == BA_CODEC_ES8311 && c->spk_addr == c->mic_addr;
    }
    if (c->spk == BA_CODEC_ES8311 && !spk_done && es8311_dac_init(dev(c->spk_addr))) return -4;
    if (c->spk == BA_CODEC_ES8388 && es8388_dac_init(dev(c->spk_addr))) return -4;
    return 0;
}

int board_audio_init(int mic_gain)
{
    if (s_ready) return 0;
    const board_audio_config_t *c = &s_cfg;
    if (mic_gain < 0) mic_gain = c->mic_gain;
    i2c_lock();
    const int rc = init_locked(c, mic_gain);
    i2c_unlock();
    if (rc) return rc;
    s_ready = 1;
    ESP_LOGI(TAG, "audio up: I2C %d (SDA %d, SCL %d), I2S %d (MCLK %d, BCLK %d, WS %d, out %d, in %d)",
             c->i2c_port, c->sda, c->scl, c->i2s_port, c->mclk, c->bclk, c->ws, c->dout, c->din);
    return 0;
}

void board_audio_configure(const board_audio_config_t *c)
{
    board_audio_rx_stop();
    i2c_lock();
    if (s_bus) {  // (only if we brought it up) amp and rail off, the pins and the bus given back
        if (s_cfg.amp.kind != BA_CTL_NONE) ctl_set(&s_cfg.amp, false, false);
        if (s_cfg.power.kind != BA_CTL_NONE) ctl_set(&s_cfg.power, false, false);
        if (s_cfg.amp.kind == BA_CTL_GPIO) gpio_reset_pin(s_cfg.amp.pin);
        if (s_cfg.power.kind == BA_CTL_GPIO) gpio_reset_pin(s_cfg.power.pin);
    }
    for (int i = 0; i < s_ndev; i++) i2c_master_bus_rm_device(s_dev[i].h);
    s_ndev = 0;
    // the write-only CH32V003's latch survives the bus teardown (only the handles go), so its
    // shadow does too -- a pin an app drove before a board change stays driven, and reads as
    // much (s_ch)
    if (s_bus && s_own_bus) i2c_del_master_bus(s_bus);
    s_bus = NULL;
    s_port = -1;
    s_sda = -1;
    s_scl = -1;
    s_hz = 100000;
    i2c_unlock();
    s_ready = 0;
    s_cfg = *c;
}

// ------------------------------------------------------------------------------ I2S
static i2s_std_config_t std_cfg(int rate, int dout, int din)
{
    const board_audio_config_t *c = &s_cfg;
    i2s_std_config_t sc = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(rate),  // MCLK = 256 x Fs
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO),
        .gpio_cfg = {.mclk = c->mclk, .bclk = c->bclk, .ws = c->ws, .dout = dout, .din = din},
    };
    return sc;
}

static int16_t s_st[1024];  // 512 stereo frames of staging (reads/writes are chunked to fit)

int board_audio_rx_start(void)
{
    if (!s_ready) return -1;
    if (s_cfg.mic == BA_CODEC_NONE) return -8;
    if (!s_rx) {
        i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(s_cfg.i2s_port, I2S_ROLE_MASTER);
        cc.dma_frame_num = 320;
        cc.dma_desc_num = 6;  // 120 ms of slack in 7.5 KB of internal DMA RAM (a camera, WiFi and TLS want theirs)
        if (i2s_new_channel(&cc, NULL, &s_rx) != ESP_OK) return -5;
        i2s_std_config_t sc = std_cfg(MIC_RATE, I2S_GPIO_UNUSED, s_cfg.din);
        if (i2s_channel_init_std_mode(s_rx, &sc) != ESP_OK) {
            i2s_del_channel(s_rx);
            s_rx = NULL;
            return -5;
        }
    }
    if (i2s_channel_enable(s_rx) != ESP_OK) return -6;
    for (int left = WARMUP_FRAMES; left > 0;) {
        size_t got;
        int want = left > 512 ? 512 : left;
        if (i2s_channel_read(s_rx, s_st, want * 4, &got, 1000) != ESP_OK) return -7;
        left -= got / 4;
    }
    return 0;
}

int board_audio_rx_read(int16_t *mono, int frames)
{
    const int slot = s_cfg.mic_slot;
    for (int done = 0; done < frames;) {
        int want = frames - done > 512 ? 512 : frames - done;
        size_t got;
        if (i2s_channel_read(s_rx, s_st, want * 4, &got, 1000) != ESP_OK) return -7;
        for (size_t i = 0; i < got / 4; i++) mono[done + i] = s_st[2 * i + slot];
        done += got / 4;
    }
    return 0;
}

void board_audio_rx_stop(void)
{
    if (!s_rx) return;
    i2s_channel_disable(s_rx);
    i2s_del_channel(s_rx);
    s_rx = NULL;
}

// n frames of mono (NULL: silence) as stereo
static int tx_write(i2s_chan_handle_t tx, const int16_t *mono, int n)
{
    for (int done = 0; done < n;) {
        int k = n - done > 512 ? 512 : n - done;
        for (int i = 0; i < k; i++) s_st[2 * i] = s_st[2 * i + 1] = mono ? mono[done + i] : 0;
        size_t put;
        if (i2s_channel_write(tx, s_st, (size_t) k * 4, &put, 1000) != ESP_OK) return -7;
        done += k;
    }
    return 0;
}

static volatile int s_underruns;

static bool IRAM_ATTR on_underrun(i2s_chan_handle_t h, i2s_event_data_t *e, void *u)
{
    (void) h;
    (void) e;
    (void) u;
    s_underruns++;
    return false;
}

int board_audio_underruns(void) { return s_underruns; }

int board_audio_play(const int16_t *mono, int n, int rate, int volume)
{
    if (!s_ready || s_rx) return -1;  // the port is capturing
    if (s_cfg.spk == BA_CODEC_NONE) return -8;
    volume = volume < 0 ? 0 : (volume > 100 ? 100 : volume);
    i2c_lock();
    i2c_master_dev_handle_t spk = dev(s_cfg.spk_addr);
    int vrc;
    if (s_cfg.spk == BA_CODEC_ES8388) {
        uint8_t mute;
        const uint8_t v = es8388_out_volume(volume, &mute);  // the analog output volume, both pairs
        vrc = wr(spk, 0x2E, v) || wr(spk, 0x2F, v) || wr(spk, 0x30, v) || wr(spk, 0x31, v);
        // Volume 0 mutes the DACs outright (DACSMUTE, DAC Control 3 0x19 bit 2): the volume
        // register's floor (-45 dB) is still audible. Read-modify-write ONLY the mute bit:
        // the register's other bits are unrelated DAC settings (the unmute-with-fade bit
        // among them -- an absolute write there takes the DAC down with the mute).
        uint8_t mreg;
        if (!vrc)
            vrc = rd(spk, 0x19, &mreg)
                  || wr(spk, 0x19, mute ? (uint8_t) (mreg | 0x04) : (uint8_t) (mreg & (uint8_t) ~0x04));
    } else {
        vrc = wr(spk, 0x32, volume ? (uint8_t) (volume * 256 / 100 - 1) : 0);
    }
    i2c_unlock();
    if (vrc) return -2;
    i2s_chan_handle_t tx;
    i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(s_cfg.i2s_port, I2S_ROLE_MASTER);
    cc.dma_frame_num = 480;
    cc.dma_desc_num = 4;  // 80 ms at 24 kHz in 7.5 KB (the audio task runs at priority 6: enough)
    cc.auto_clear = true;  // underrun -> silence, not a repeated buffer
    if (i2s_new_channel(&cc, &tx, NULL) != ESP_OK) return -5;
    i2s_std_config_t sc = std_cfg(rate, s_cfg.dout, I2S_GPIO_UNUSED);
    const i2s_event_callbacks_t cb = {.on_send_q_ovf = on_underrun};
    s_underruns = 0;
    int rc = i2s_channel_init_std_mode(tx, &sc) == ESP_OK && i2s_channel_register_event_callback(tx, &cb, NULL) == ESP_OK
                     && i2s_channel_enable(tx) == ESP_OK ? 0 : -6;
    const bool amp = s_cfg.amp.kind != BA_CTL_NONE;
    if (!rc) {
        rc = tx_write(tx, NULL, rate / 20);                               // 50 ms of silence: clocks settle
        if (!rc && amp) {
            i2c_lock();
            rc = ctl_set(&s_cfg.amp, true, false) ? -2 : 0;               // then the amp
            i2c_unlock();
        }
        if (!rc) rc = tx_write(tx, mono, n);
        if (!rc) rc = tx_write(tx, NULL, rate * 3 / 10);                  // drain the DMA ring before amp off
        if (amp) {
            i2c_lock();
            ctl_set(&s_cfg.amp, false, false);
            i2c_unlock();
        }
        i2s_channel_disable(tx);
    }
    i2s_del_channel(tx);
    return rc;
}

#endif  // !CONFIG_BABYTALK_BOARD_CUSTOM
