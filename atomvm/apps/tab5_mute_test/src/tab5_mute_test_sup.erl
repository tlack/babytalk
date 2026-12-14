%% The mute test's dialog: the same listener as tab5_wifi_log's (listen_demo's wake phrase
%% and threshold), with the mute state layered on top of its replies.
%%
%% The device starts muted. The listener's replies follow the mute state, so the test is
%% audible: while muted, the speaker is silent (voice volume 0 -- the ES8388 mutes its DACs
%% outright at 0, DAC Control 3 bit 2); while unmuted, each command is echoed back. The
%% commands that flip the state:
%%
%%   "start talking out loud" -> unmuted
%%   "shut up"                -> muted
%%
%% Every transition is logged ("UNMUTED ..."/"MUTED ...") and spoken (when unmuted, so you
%% hear the state change as well as read it).

-module(tab5_mute_test_sup).
-behaviour(supervisor).
-export([start_link/0, init/1]).

%% From listen_demo_sup: tools/wake_phrases/wake_up_tomato_face.json, 98% detection at -21
-define(SPELLINGS, [<<"wake up tomato face">>, <<"wake up to mato face">>, <<"wake up to meato face">>,
                    <<"wake up to meatto face">>, <<"wake up to meadow face">>, <<"wake up t martr face">>,
                    <<"wake up to marto face from">>, <<"wake up to matle face">>, <<"wake up to midto face">>,
                    <<"wake up tomato faceo">>, <<"wake up tomato face a">>, <<"wake up tomato face f">>]).

start_link() ->
    supervisor:start_link({local, ?MODULE}, ?MODULE, []).

init([]) ->
    Listener = #{
        notify => tab5_mute_test_responder,
        audio => m5stack_tab5,
        spellings => ?SPELLINGS,
        threshold => -21.0,
        muted => true  %% the test starts muted: "start talking out loud" unmutes
    },
    {ok, {#{strategy => one_for_one, intensity => 5, period => 60},
          [#{id => responder, start => {tab5_mute_test_responder, start_link, []}},
           #{id => listener, start => {babytalk_listener, start_link, [babytalk_listener, Listener]}}]}}.
