%% The mute test: is the ES8388's DAC actually silent at volume 0?
%%
%% The device starts MUTED. Waking it with the usual wake phrase ("wake up tomato face")
%% and saying "start talking out loud" unmutes it; "shut up" mutes it again. Every mute and
%% unmute is logged, and the app's log streams over HTTP like tab5_wifi_log's:
%%
%%   GET /       an HTML page that follows the log (EventSource)
%%   GET /logs   the log itself, as a Server-Sent Events stream: curl -N http://<ip>:8080/logs
%%
%% The listener replies to every command out loud, so the test is audible as well as logged:
%% muted, a reply is silence (0 DMA underruns would tell you the DAC ran, not that it was
%% heard); unmuted, you hear "Unmuted" and "Muted" confirmations and the echoes.
%%
%% Like tab5_wifi_log, it powers the Tab5's on-board C6 as its first act -- the radio's rail
%% is an expander pin nothing else drives, and esp_hosted stops looking for its SDIO link
%% about five seconds after reset. See atomvm/README.md ("A switched board part on an
%% expander pin").
-module(tab5_mute_test).
-export([start/0]).

-define(C6_ADDR, 16#44).  %% Tab5: the PI4IOE5V6408 whose pin 0 is WLAN_PWR_EN
-define(C6_PIN, 0).

-define(HTTP_PORT, 8080).

start() ->
    %% The C6 has to be powered within the first seconds of boot (see the header): the sink
    %% first, so its startup is logged, then the rail, then everything else.
    {ok, _} = tab5_mute_test_sink:start_link(),
    power_c6(),
    {Ssid, Psk} = wifi_creds:get(),
    {ok, {Ip, _, _}} = network:wait_for_sta([{ssid, Ssid}, {psk, Psk}], 30000),
    serve(Ip),
    listener(),
    memory_reporter(),
    timer:sleep(infinity).

%% The C6's rail, before anything else. The I2C bus comes from the board's preset (the Tab5's
%% system I2C, SDA 31 / SCL 32), so only the expander's part and pin are named here.
power_c6() ->
    {ok, Preset} = babytalk:audio_preset(m5stack_tab5),
    I2c = maps:get(i2c, Preset),
    Result = babytalk:io_pin_set(I2c, {pi4ioe5v6408, ?C6_ADDR}, ?C6_PIN, 1),
    tab5_mute_test_sink:log("tab5_mute_test: C6 rail on (expander 0x~s pin ~p) -> ~p~n",
                            [integer_to_list(?C6_ADDR, 16), ?C6_PIN, Result]),
    Result.

serve(Ip) ->
    Pid = http_server:start_server(?HTTP_PORT, [{"*", tab5_mute_test_http, []}]),
    tab5_mute_test_sink:log("tab5_mute_test: log on http://~s:~p/ -- and GET /logs as a stream~n",
                            [ip_to_string(Ip), ?HTTP_PORT]),
    Pid.

listener() ->
    case tab5_mute_test_sup:start_link() of
        {ok, _Pid} ->
            tab5_mute_test_sink:log("tab5_mute_test: MUTED at start; say the wake phrase, then"
                                    " \"start talking out loud\" to unmute, \"shut up\" to mute~n", []);
        Error ->
            tab5_mute_test_sink:log("tab5_mute_test: listener failed: ~p~n", [Error])
    end,
    ok.

memory_reporter() ->
    Free = erlang:system_info(esp32_free_heap_size),
    Largest = erlang:system_info(esp32_largest_free_block),
    Minimum = erlang:system_info(esp32_minimum_free_size),
    tab5_mute_test_sink:log(
        "tab5_mute_test: free heap => ~p, largest free block => ~p, minimum free => ~p\n",
        [Free, Largest, Minimum]
    ),
    timer:sleep(60000),
    memory_reporter().

ip_to_string({A, B, C, D}) ->
    io_lib:format("~p.~p.~p.~p", [A, B, C, D]).
