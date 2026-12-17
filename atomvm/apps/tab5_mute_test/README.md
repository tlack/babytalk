# tab5_mute_test

A test for the ES8388's DAC mute: is the speaker actually silent at voice volume 0?
(board_audio.c mutes the DACs outright at volume 0 -- DAC Control 3, 0x19, bit 2 -- instead
of leaving the analog volume register at its -45 dB floor, which is still audible.)

The device **starts muted**. Wake it with the usual phrase and talk to it:

- **"start talking out loud"** after the wake phrase -> **unmuted**: the device says
  "Unmuted. Start talking out loud." and echoes commands aloud from then on.
- **"shut up"** (also heard as "shot up") after the wake phrase -> **muted**: the listener
  goes silent the moment the command lands -- the pending ready chime, replies, echoes and
  the wake/decoding chimes all play at volume 0 from then on. The mic keeps listening, so
  "start talking out loud" can always undo it. (Muting itself is not confirmed out loud --
  the whole point is that nothing plays; the log records the transition.)

Every transition is logged (`MUTED`, `UNMUTED (was muted)`, `MUTED (already muted)`) and
the log streams over HTTP exactly like [tab5_wifi_log](../tab5_wifi_log/README.md)'s:

    GET /       an HTML page that follows the log (EventSource)
    GET /logs   the log as a Server-Sent Events stream: curl -N http://<ip>:8080/logs

## 1. Configure

WiFi credentials come from `wifi_creds`, exactly like every other app here
([Example apps](../../README.md#example-apps)):

    atomvm/gen_wifi_creds.sh atomvm/apps/tab5_mute_test

Or by hand: `cp src/wifi_creds.erl.example src/wifi_creds.erl` and fill in your network.

## 2. Build and flash

The firmware has to be a Tab5 build (`esp32p4_pre_c6_tab5` for pre-v3.0 P4 silicon,
`esp32p4_c6_tab5` otherwise; see [Build and flash](../../README.md#build-and-flash)):

    cd atomvm
    IDF_PATH=~/esp/esp-idf-5.5.5 ./build.sh esp32p4_pre_c6_tab5
    esptool.py --chip esp32p4 -p /dev/ttyACM0 write_flash 0x0 \
        ~/build/atomvm-out-esp32p4_pre_c6_tab5/atomvm-babytalk.img

then the app (it went where every other app goes, `main.avm` at 0xA90000):

    cd atomvm/apps/tab5_mute_test
    mix atomvm.packbeam
    esptool.py --chip esp32p4 -p /dev/ttyACM0 write_flash 0xA90000 tab5_mute_test.avm

## 3. What to expect in the log

    data: tab5_mute_test: C6 rail on (expander 0x44 pin 0) -> ok
    data: tab5_mute_test: log on http://192.168.4.42:8080/ -- and GET /logs as a stream
    data: tab5_mute_test: MUTED at start; say the wake phrase, then "start talking out loud" to unmute, "shut up" to mute
    data: tab5_mute_test: listening (listen_demo's log lines)
    data: [1234] tab5_mute_test: MUTED
    data: [4567]   heard <<"wake up toato fa">> (score 96.5000)
    data: [4670] AWAKE (score 96.5000) -- listening for a command
    data: [5123] COMMAND <<"start talking out loud">>
    data: [5123]       [muted]
    data: [5123] UNMUTED (was muted)
    data: [6789] SAID <<"Unmuted. Start talking out loud.">>
    ...
    data: [12345] COMMAND <<"shut up">>
    data: [12345]       [unmuted]
    data: [12345] MUTED (was unmuted)

From there on, `SAID` lines still appear -- the listener still speaks replies (the words go
through the synthesis and play pipeline, and the play still runs), but the listener is
muted, so the play is at volume 0 and you hear nothing until the next `UNMUTED`. Same for
the wake/decoding/ready chimes: logged as plays, silent to the ear. If you hear a reply
while the log says muted, that is the bug this app exists to catch.

## What it logs

- `tab5_mute_test: C6 rail on ...` -- the C6 powered (see tab5_wifi_log's README; it has to
  happen in the first seconds after reset).
- `tab5_mute_test: MUTED at start; ...` -- the test is armed.
- `[ms] tab5_mute_test: MUTED` -- the responder's initial state, stamped with the boot time.
- `  heard <text> (score <score>)`, `AWAKE ...`, `COMMAND <text>`, `SAID <text>` -- the
  listener's dialog, as in tab5_wifi_log.
- `      [muted]` / `      [unmuted]` -- the state a COMMAND was answered in (the reply is
  silence when muted).
- `UNMUTED (was muted)` / `MUTED (was unmuted)` / `MUTED (already muted)` -- the transitions
  under test.
- `  <term>` -- anything else the listener reports.
- the memory report every 60 seconds, as in tab5_wifi_log.
