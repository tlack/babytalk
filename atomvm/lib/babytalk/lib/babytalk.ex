defmodule BabyTalk do
  @moduledoc """
  On-device speech to text and text to speech for AtomVM on the ESP32-S3 and ESP32-P4: a
  thin wrapper over the Erlang `:babytalk` module (see `atomvm/lib/babytalk/src/babytalk.erl`
  for the details).

      :ok = BabyTalk.audio_config(%{board: :waveshare_p4_wifi6, amp: {:gpio, 53}})
      {:ok, text, info} = BabyTalk.transcribe_sync(pcm16_mono_16khz, 10_000)
  """
  defdelegate transcribe(pcm), to: :babytalk
  defdelegate transcribe_sync(pcm, timeout), to: :babytalk
  defdelegate listen(chunk_ms), to: :babytalk
  defdelegate stop_listening(), to: :babytalk
  defdelegate stop_listening(ref), to: :babytalk
  defdelegate record(secs), to: :babytalk
  defdelegate say(text), to: :babytalk
  defdelegate say(text, opts), to: :babytalk
  defdelegate say_sync(text, timeout), to: :babytalk
  defdelegate say_sync(text, opts, timeout), to: :babytalk
  defdelegate play(pcm, rate), to: :babytalk
  defdelegate play(pcm, rate, volume), to: :babytalk
  defdelegate tones(notes, volume), to: :babytalk
  defdelegate rms(pcm), to: :babytalk
  defdelegate speak(text), to: :babytalk
  defdelegate speak(text, volume), to: :babytalk
  defdelegate phrase(spellings), to: :babytalk
  defdelegate cache(bytes), to: :babytalk
  defdelegate info(), to: :babytalk
  defdelegate heap_info(), to: :babytalk
  defdelegate reserve_at_boot(on), to: :babytalk
  defdelegate audio_config(), to: :babytalk
  defdelegate audio_config(board_or_changes), to: :babytalk
  defdelegate audio_preset(name), to: :babytalk
  defdelegate audio_presets(), to: :babytalk
end
