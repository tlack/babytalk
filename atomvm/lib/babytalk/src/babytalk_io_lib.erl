%% The io expander vocabulary and the boards' pin functions, for babytalk's io expander
%% functions (io_pin_set/4, io_pin_get/2, io_status/2 -- those are the only callers, and only
%% exp_to/1, pin_get/2 and status/2 are called from babytalk.erl: export nothing else).
%%
%% babytalk.erl keeps the high-level functions and the NIFs; this module holds the data and
%% the shape checks: an expander's atom -> the C driver's kind number, and -- per supported
%% board -- what each pin of each expander the board carries does.
-module(babytalk_io_lib).

-export([exp_to/1, pin_count/1, pin_get/2, status/2]).

%% An expander atom -> the BA_CTL_* kind number the C driver dispatches on (the encoding the
%% amp/power switches in audio_config/1 use). Unknown atom: {bad_value, [expander]}.
exp_to(ch32v003) -> 2;
exp_to(pca9555) -> 3;
exp_to(pi4ioe5v6408) -> 4;
exp_to(_Exp) -> throw({bad_value, [expander]}).

pin_count(2) -> 8;
pin_count(3) -> 16;
pin_count(4) -> 8.

%% babytalk:io_pin_get/2: one pin's level. Part is {Expander, Address}, Pin within the
%% expander's range. The NIF answers 0 | 1, or errors; the write-only ch32v003's pins have no
%% known state before the driver first drives the chip ({error, unknown_state}).
pin_get(Part, Pin) when is_integer(Pin) ->
    case Part of
        {Exp, Addr} when is_atom(Exp) ->
            Kind = exp_to(Exp),
            case Pin >= 0 andalso Pin < pin_count(Kind) of
                true ->
                    case babytalk:io_pin_get_nif(Kind, Addr, Pin) of
                        Level when is_integer(Level) -> {ok, Level};
                        {error, Reason} -> {error, Reason}
                    end;
                false ->
                    {error, {bad_value, [pin]}}
            end;
        _ ->
            {error, {bad_value, [expander]}}
    end;
pin_get(_Part, _Pin) ->
    {error, {bad_value, [pin]}}.

%% babytalk:io_status/2: every pin of one of Board's expanders, as
%% #{Pin => #{state => 0 | 1 | unknown, function => atom()}}. Part must be one of the board's
%% expanders (board_pins/1 is the check that Expander really is the chip at Address); the
%% custom board takes any expander, and a pin its definition (custom_pins/0) does not name
%% starts with the function unknown.
status(Board, {Exp, Addr}) when is_atom(Board), is_atom(Exp) ->
    Kind = exp_to(Exp),
    case board_pins(Board) of
        any_pins ->
            pins(Kind, Addr, fun(_P) -> unknown end);
        Maps ->
            case maps:find({Exp, Addr}, Maps) of
                {ok, Funs} -> pins(Kind, Addr, fun(P) -> maps:get(P, Funs, unknown) end);
                error -> {error, {no_expander, Board}}
            end
    end;
status(_Board, _Part) ->
    {error, {bad_value, [board]}}.

pins(Kind, Addr, Fun) ->
    case babytalk:io_pins_nif(Kind, Addr) of
        {error, Reason} ->
            {error, Reason};
        {Levels, Known} when is_integer(Levels), is_integer(Known) ->
            maps:from_list([{P, #{state => state(Levels, Known, P), function => Fun(P)}}
                            || P <- lists:seq(0, pin_count(Kind) - 1)])
    end.

state(Levels, Known, P) ->
    Bit = 1 bsl P,
    case Known band Bit of
        0 -> unknown;
        _ when Levels band Bit =:= 0 -> 0;
        _ -> 1
    end.

%% What each board's expander pins do, from the boards' documentation: the M5Stack Tab5's
%% factory firmware (M5Tab5-UserDemo, platforms/tab5/components/m5stack_tab5/m5stack_tab5.c)
%% and the PI4IOE5V6408 datasheet; LilyGO's LilyGoLib hardware notes for the T-LoRa Pager;
%% docs/BOARD_WAVESHARE_S3_CAM.md (its vendor's expander pin comments are copied from another
%% board, so only the two pins confirmed on the board are named). One entry per expander a
%% board carries, keyed by its part tuple; a pin the documentation shows connected to nothing
%% is `unused', a pin it doesn't name is left out (io_status/2 then reports `unknown').
board_pins(m5stack_tab5) ->
    #{{pi4ioe5v6408, 16#43} =>
          #{0 => wifi_antenna, 1 => amp_enable, 2 => ext_5v_power, 3 => unused,
            4 => lcd_reset, 5 => touch_reset, 6 => camera_reset, 7 => hp_detect},
      {pi4ioe5v6408, 16#44} =>
          #{0 => c6_power, 1 => unused, 2 => unused, 3 => usb_5v_power,
            4 => poweroff_pulse, 5 => quick_charge_enable,  %% active low
            6 => usb_c_detect, 7 => charge_enable}};
board_pins(waveshare_s3_cam) ->
    #{{ch32v003, 16#24} =>
          #{4 => amp_enable, 6 => audio_power}};
board_pins(lilygo_t_lora_pager) ->
    #{{pca9555, 16#20} =>
          #{0 => haptic_enable, 1 => amp_enable, 2 => kb_reset, 3 => lora_power,
            4 => gnss_power, 5 => nfc_power, 6 => unused,  %% the doc's display reset: no connect
            7 => gnss_reset, 9 => ext_ce, 10 => kb_power, 11 => ext_socket,
            12 => sd_detect, 14 => sd_power}};
board_pins(waveshare_p4_wifi6) ->
    #{};  %% its amp is a GPIO; the board carries no expander
board_pins(custom) ->
    custom_pins();
board_pins(Board) ->
    throw({unknown_board, Board}).

%% The custom board (CONFIG_BABYTALK_BOARD_CUSTOM, or any board built from parts the built-in
%% presets don't cover): `any_pins' makes io_status(custom, Part) accept any expander and
%% report every pin as `unknown'. To describe your board, replace `any_pins' with a map like
%% the built-in boards' above -- one entry per expander, keyed by {Expander, Address}, and per
%% pin what it switches on your board (or unused for a pin connected to nothing) -- and
%% rebuild the app. See atomvm/README.md, "Reading expander pins".
custom_pins() -> any_pins.
