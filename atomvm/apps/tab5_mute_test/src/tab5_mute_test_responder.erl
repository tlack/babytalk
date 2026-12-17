%% The listener's subscriber: the mute state lives here.
%%
%% The device starts MUTED (the listener starts with muted => true). A wake phrase starts a
%% command window; the command decides:
%%   "start talking out loud" -> unmute (the listener speaks again: it confirms out loud
%%                               with "Unmuted. Start talking out loud.", then echoes)
%%   "shut up" (often heard as "shot up") -> mute (the listener goes silent the moment the
%%                               mute cast lands: the pending ready chime, replies and echoes
%%                               all play at volume 0 from then on)
%% Anything else echoes back as usual -- silently while muted: the say/2 still runs and the
%% SAID line still logs, so the pipeline is proven live, only the DAC is muted.
%%
%% The mute is the listener's mute/1, which scales every queued item to volume 0; at volume
%% 0 board_audio.c mutes the ES8388's DACs outright (DAC Control 3, 0x19, bit 2), so the
%% silence is real silence, not -45 dB. The mic and the wake phrase keep working either way:
%% the point of the test is that "shut up" can always be undone by voice alone.

-module(tab5_mute_test_responder).
-behaviour(gen_server).
-export([start_link/0, init/1, handle_call/3, handle_cast/2, handle_info/2]).

start_link() -> gen_server:start_link({local, ?MODULE}, ?MODULE, [], []).

init([]) ->
    %% the app's own startup lines say this too; the state is here, with the listener
    tab5_mute_test_sink:log("tab5_mute_test: MUTED~n", []),
    {ok, #{muted => true}}.
handle_call(_R, _F, S) -> {reply, ok, S}.
handle_cast(_M, S) -> {noreply, S}.

handle_info({babytalk_listener, {heard, Text, Score}}, S) ->
    log("  heard ~p (score ~.4f)", [Text, 100.0 + Score]), {noreply, S};
handle_info({babytalk_listener, {wake, _Text, Score}}, S) ->
    log("AWAKE (score ~.4f) -- listening for a command", [100.0 + Score]), {noreply, S};
handle_info({babytalk_listener, {command, Text}}, S = #{muted := Muted}) ->
    log("COMMAND ~p~n      [~s]", [Text, case Muted of true -> "muted"; false -> "unmuted" end]),
    case command(Text) of
        mute when Muted ->
            log("MUTED (already muted)~n", []),
            {noreply, S};
        mute ->
            %% mute before logging: the pending ready chime and everything queued after
            %% plays at volume 0 from this cast on
            babytalk_listener:mute(babytalk_listener),
            log("MUTED (was unmuted)~n", []),
            {noreply, S#{muted := true}};
        unmute ->
            babytalk_listener:unmute(babytalk_listener),
            log("UNMUTED (was muted)~n", []),
            babytalk_listener:say(babytalk_listener, <<"Unmuted. Start talking out loud.">>),
            {noreply, S#{muted := false}};
        echo ->
            Reply = case Text of
                        <<>> -> <<"Sorry, I didn't catch that.">>;
                        _ -> [<<"You said: ">>, Text]
                    end,
            babytalk_listener:say(babytalk_listener, Reply),
            {noreply, S}
    end;
handle_info({babytalk_listener, {said, Text}}, S) ->
    log("SAID ~p~n", [Text]), {noreply, S};
handle_info({babytalk_listener, Other}, S) ->
    log("  ~p~n", [Other]), {noreply, S}.

%% "start talking out loud" unmutes, "shut up" (also heard as "shot up") mutes, anything
%% else echoes. Matches are on the words: transcription comes out with odd spacing and the
%% odd wrong word, so look for the phrase's words in order rather than the exact string.
command(Text) ->
    Words = words(Text),
    case {has(Words, [<<"start">>, <<"talking">>, <<"out">>, <<"loud">>]),
          has(Words, [<<"shut">>, <<"up">>]) orelse has(Words, [<<"shot">>, <<"up">>])} of
        {true, _} -> unmute;
        {_, true} -> mute;
        _ -> echo
    end.

words(Bin) ->
    [W || W <- binary:split(Bin, [<<" ">>, <<"\n">>, <<",">>, <<".">>, <<"!">>, <<"?">>], [global, trim_all]),
          W =/= <<>>].

has(Words, Sub) -> sublist(Words, Sub).

%% AtomVM's estdlib has no lists:prefix/2: compare lengths and take/2 instead.
sublist([], _) -> false;
sublist(Words, Sub) ->
    case length(Sub) =< length(Words)
         andalso lists:sublist(Words, length(Sub)) =:= Sub of
        true -> true;
        false -> sublist(tl(Words), Sub)
    end.

%% Each line stamped with milliseconds since boot, to read latencies off the serial log.
log(Fmt, Args) ->
    tab5_mute_test_sink:log("[~b] " ++ Fmt ++ "\n", [erlang:monotonic_time(millisecond) | Args]).
