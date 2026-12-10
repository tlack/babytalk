# IO expander pins, board by board

`babytalk:io_status/2` reports the **raw level** of every pin of a board's IO expanders,
alongside the pin's function from `babytalk_io_lib.erl`. Whether a level means a function is
"on" depends on the pin's polarity -- enables are mostly active-high, quick charge on the
Tab5 is active-low, and reset lines are active-low everywhere (low = held in reset). This
document maps every supported board's expanders: the pins, their functions and polarity, and
the pull resistors -- the expander chips' internal ones (which BabyTalk leaves at their
power-on defaults) and the board's own. Sources are listed at the end; where the
documentation only implies a polarity, the table says *presumed*.

## The three expander chips

| | pins | internal pulls | what a read returns |
|---|---|---|---|
| **Diodes PI4IOE5V6408** | 8 | power-on default: **every pin pulled down**, enabled | input status register 0x0F holds the **input** pins' levels; driven outputs read from direction/output/Hi-Z (0x03/0x05/0x07) -- output pins left high-impedance report `unknown` |
| **PCA9555 / TCA9555 / XL9555** | 16 | none (no pull configuration) | input ports 0x00/0x01: every pin's **actual level**, driven or not |
| **WCH CH32V003** (Waveshare's firmware) | 8 | none (no pull configuration, no reads at all) | the driver's output shadow; `{error, unknown_state}` before the driver first drives the chip -- first use makes all eight pins outputs, all low |

The PI4IOE5V6408's power-on default is measurable and matters: both its pull registers
(enable 0x0B, select 0x0D) read `ff` and `00` on a cold-booted board -- all eight pins
weakly **pulled down**. BabyTalk never writes the pull registers, so a board that last ran
other firmware keeps *that* firmware's pull configuration until the next cold power-on.
(Firmware built with `CONFIG_BABYTALK_DEBUG` can read the pull registers: see
`babytalk:io_probe/2`, atomvm/README.md.)

## M5Stack Tab5

Two PI4IOE5V6408, at `0x43` (peripherals) and `0x44` (power), on the board's system I2C
(SDA 31, SCL 32). The C6's rail (0x44 pin 0) is the pin an app has to raise itself -- the
README's "A switched board part on an expander pin".

### 0x43 -- peripherals

| pin | function | polarity | idle level on this firmware |
|---|---|---|---|
| 0 | `wifi_antenna` | active-high: 1 selects the external antenna | 0 (internal antenna) |
| 1 | `amp_enable` | **active-high**: 1 = NS4150B amp on | 0 when nothing plays (the amp runs only while audio streams) |
| 2 | `ext_5v_power` | *presumed* active-high (the factory drives it high as its operating state) | 0 |
| 3 | `unused` | -- | 0 |
| 4 | `lcd_reset` | **active-low**: 0 = LCD held in reset | 0 (the factory latches it low deliberately; there is no pull-up on the LCD side of the net) |
| 5 | `touch_reset` | **active-low**: 0 = touch controller held in reset | 1 -- the controller is out of reset and running; a board pull-up holds the line |
| 6 | `camera_reset` | **active-low** | 0 |
| 7 | `hp_detect` | input, 1 = headphones plugged | 0 (jack empty) |

### 0x44 -- power

| pin | function | polarity | idle level on this firmware |
|---|---|---|---|
| 0 | `c6_power` | **active-high**: 1 = ESP32-C6 powered | 1 once the app has raised it (the C6's SDIO link has to be up within about five seconds of reset) |
| 1 | `unused` | -- | 0 |
| 2 | `unused` | -- | 0 |
| 3 | `usb_5v_power` | *presumed* active-high (factory init drives it high); an **enable, not a detect** -- measured 0 whether the USB cable is plugged or the board is on battery | 0 |
| 4 | `poweroff_pulse` | a pulse, not a level: three pulses signal the power-off; rests low | 0 |
| 5 | `quick_charge_enable` | **active-low**: 0 = quick charge enabled | 1 -- a board pull-up holds the line deasserted |
| 6 | `usb_c_detect` | input, 1 = detected; measured 0 with the console USB-C plugged, so it watches something else (the OTG/socket port or the charge path), not that jack | 0 |
| 7 | `charge_enable` | **active-high**: 1 = charging enabled | 0 |

### Pull configuration on the Tab5

- **Internal**: on a cold-booted board both expanders sit at their power-on defaults -- every
  pin weakly pulled **down** (measured: pull enable `ff`, pull select `00` on both). The
  factory firmware configures selected pull-*ups* instead, but that configuration only lives
  as long as the expanders have power; a cold power-on resets it.
- **External**: two board pull-ups are proven, by pins that read high *against* the enabled
  internal pull-downs: the quick-charge net (0x44 pin 5) and the touch-reset net (0x43 pin
  5). The LCD-reset net has no pull-up on the LCD side (the factory firmware says so in a
  comment, and it reads 0).
- Practical consequence: an enable resting at its board-default via a pull-up is the robust
  state -- it survives cold boots and firmware that never touches the pin. Driving an
  actively-low line like quick charge high (or low -- **low enables quick charge**) is a
  deliberate act, and stays driven until a cold power-on.

## LilyGO T-LoRa Pager

One XL9555 (PCA9555-compatible) at `0x20`. The amp on pin 1 is active-high -- confirmed by
this project's preset, which drives it that way and speaks.

| pin | function | polarity |
|---|---|---|
| 0 | `haptic_enable` | *presumed* active-high |
| 1 | `amp_enable` | **active-high** |
| 2 | `kb_reset` | **active-low** (reset convention) |
| 3 | `lora_power` | *presumed* active-high |
| 4 | `gnss_power` | *presumed* active-high |
| 5 | `nfc_power` | *presumed* active-high |
| 6 | `unused` | the hardware notes list a display reset here, marked "no connect" |
| 7 | `gnss_reset` | **active-low** (reset convention) |
| 8 | -- | not named in the documentation |
| 9 | `ext_ce` | the external socket's nRF24 line select: low = RX, high = TX |
| 10 | `kb_power` | *presumed* active-high |
| 11 | `ext_socket` | free pin, wired to the external socket |
| 12 | `sd_detect` | input (SD card inserted) |
| 13 | -- | not named in the documentation |
| 14 | `sd_power` | *presumed* active-high |
| 15 | -- | not named in the documentation |

**Pulls**: the XL9555 has no pull configuration; pins nobody drives float, and the board's
pulls are not documented in the hardware notes. The power enables are only *presumed*
active-high: the hardware notes name them "power supply enable", and this project drives
none of them -- treat them as read-only facts until a board owner confirms a polarity.

## Waveshare ESP32-S3-CAM

One CH32V003 at `0x24`, running Waveshare's expander firmware: write-only, no per-pin
direction, no reads. The vendor's pin comments are copied from another board
([the board notes](BOARD_WAVESHARE_S3_CAM.md)), so only the two pins confirmed on the board
are named.

| pin | function | polarity |
|---|---|---|
| 4 | `amp_enable` | **active-high** (confirmed by ear, per the board notes) |
| 6 | `audio_power` | **active-high** (raised before the codecs come up) |
| others | -- | unknown: the vendor's comments are not trustworthy, and the chip answers no reads |

**Pulls**: none configurable. The first drive makes all eight pins outputs (all low), so
after the first `io_pin_set/4` or the audio bring-up the pins are driven, not pulled. Before
that, io_status reports every state as `unknown`.

## Waveshare ESP32-P4-WIFI6

No expander: the amp is a GPIO (53) and the audio rail is not switched. Nothing for
`io_status/2` to read; `io_pin_get/2` and `io_pin_set/4` have no expander to address.

## Custom boards

The expander driver is board-independent, so on a custom board (`CONFIG_BABYTALK_BOARD_CUSTOM`,
or any board built from parts the presets don't cover) `io_pin_get/2` and `io_pin_set/4` work
the same. `io_status(custom, Part)` accepts any expander and reports every pin's function
`unknown` until `custom_pins()` in `babytalk_io_lib.erl` describes the board -- one map per
expander, keyed by `{Expander, Address}`, per pin a function name of your choosing or
`unused`; a pin the map leaves out stays `unknown`. How to fill it in: atomvm/README.md,
"Reading expander pins". When writing the map, note the polarity in the name or a comment --
the table's `quick_charge_enable`/`lcd_reset` distinction is exactly the kind of thing a
future reader needs spelled out.

## Sources

- M5Stack Tab5 factory firmware: [M5Tab5-UserDemo](https://github.com/m5stack/M5Tab5-UserDemo),
  `platforms/tab5/components/m5stack_tab5/m5stack_tab5.c` -- pin assignments, register
  writes (direction, output, pull enable 0x0B / pull select 0x0D, high-impedance), and the
  quick-charge / power-off logic.
- PI4IOE5V6408 datasheet (Diodes Incorporated) -- register map and the input status
  register's "GPIOs set as inputs" semantics; the pull registers' power-on defaults.
- LilyGO: [LilyGoLib hardware notes](https://github.com/Xinyuan-LilyGO/LilyGoLib/blob/master/docs/hardware/lilygo-t-lora-pager.md)
  -- the T-LoRa Pager's XL9555 pin assignments.
- [docs/BOARD_WAVESHARE_S3_CAM.md](BOARD_WAVESHARE_S3_CAM.md) -- the S3-CAM's expander
  (its vendor's pin comments are copied from another board; the two named pins are the ones
  confirmed on the board).
- Measurements on a Tab5 (this project's runs): pin levels, pull registers, and the
  board-pull-up-versus-internal-pull-down readings behind the Tab5 tables.
