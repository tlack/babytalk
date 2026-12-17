%% The application's log: the last ?KEEP lines, and every new line pushed to each subscriber
%% (an HTTP request streaming /logs).
%%
%% It is also the listener's subscriber, so the lines the listener's events turn into are
%% the responder's -- the mute state, the wake phrase and the commands it heard.

-module(tab5_mute_test_sink).
-behaviour(gen_server).
-export([start_link/0, log/2, subscribe/1, unsubscribe/1, backlog/0]).
-export([init/1, handle_call/3, handle_cast/2, handle_info/2]).

-define(KEEP, 100). %% lines kept for a client that connects later.

start_link() ->
    gen_server:start_link({local, ?MODULE}, ?MODULE, [], []).

%% One line: to the console (io:format/2) and to every stream. Format + args, so a log line
%% can never be mistaken for a format string.
log(Format, Args) ->
    Line = iolist_to_binary(io_lib:format(Format, Args)),
    io:format(Format, Args),
    gen_server:cast(?MODULE, {line, Line}),
    ok.

%% The HTTP handler subscribes for its own pid; it gets {log, Line} messages (backlog first).
%% The sink monitors the pid, so a handler that dies without unsubscribing is dropped.
subscribe(Pid) ->
    gen_server:call(?MODULE, {subscribe, Pid}).

unsubscribe(Pid) ->
    gen_server:cast(?MODULE, {unsubscribe, Pid}).

%% Sends the accumulated log lines (up to the most recent ?KEEP to the first
%% connected client, then flush - to save as much memory for STT/TTS as possible.
backlog() ->
    gen_server:call(?MODULE, backlog).

init([]) ->
    {ok, {[], []}}.  %% {lines newest first, [{monitor ref, pid} of each subscriber]}

handle_call({subscribe, Pid}, _From, {Lines, Subs}) ->
    Ref = monitor(process, Pid),
    {reply, ok, {Lines, [{Ref, Pid} | Subs]}};
handle_call(backlog, _From, {Lines, Subs}) ->
    {reply, lists:reverse(Lines), {[], Subs}};
handle_call(_Request, _From, S) ->
    {reply, ok, S}.

handle_cast({line, Line}, {Lines, []}) ->
    {noreply, {keep(Line, Lines), []}};
handle_cast({line, Line}, {[], Subs}) ->
    [Pid ! {log, Line} || {_, Pid} <- Subs],
    {noreply, {[], Subs}};
handle_cast({line, Line}, {Lines, Subs}) ->
    lists:foreach(fun({_, Pid}) ->
        [Pid ! {log, Line0} || Line0 <- lists:reverse(Lines ++ [Line])] end,
        Subs
    ),
    {noreply, {[], Subs}};
handle_cast({unsubscribe, Pid}, {Lines, Subs}) ->
    {noreply, {Lines, drop(Pid, Subs)}};
handle_cast(_Msg, S) ->
    {noreply, S}.

%% A subscriber went away without unsubscribing (its handler crashed or the socket died).
handle_info({'DOWN', Ref, process, _Pid, _Reason}, {Lines, Subs}) ->
    {noreply, {Lines, lists:keydelete(Ref, 1, Subs)}};

handle_info(_Msg, S) ->
    {noreply, S}.

keep(Line, Lines) when length(Lines) >= ?KEEP ->
    keep(Line, lists:sublist(Lines, ?KEEP - 1));
keep(Line, Lines) ->
    [Line | Lines].

%% Take a subscriber out, and stop its monitor (dropping any pending 'DOWN' with it).
drop(Pid, Subs) ->
    case lists:keytake(Pid, 2, Subs) of
        {value, {Ref, _}, Rest} -> demonitor(Ref, [flush]), Rest;
        false -> Subs
    end.
