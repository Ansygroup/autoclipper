# AutoClipper

Turn a long video into vertical (9:16) highlight clips with burned-in karaoke captions. Free, open source, runs on your computer. Your video is never uploaded anywhere.

**Demo and example clips:** https://ansygroup.github.io/autoclipper/

## What it does

1. Transcribes the video locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (word timestamps).
2. Scores every sentence-aligned window of 20 to 45 seconds. The score mixes speech pace, hook words (why, how, never, secret, mistake...), numbers, loudness variation and a strong opening line.
3. Picks the top non-overlapping clips.
4. Cuts each one with ffmpeg to 1080x1920 H.264 + AAC with karaoke captions (current word highlighted).

Real test: an 18 minute public-domain speech (JFK at Rice University, Wikimedia Commons) became 5 clips in 1.5 minutes on one CPU core (tiny.en model). See the demo page.

## Install

```
pip install -r requirements.txt
```
You also need ffmpeg with libass on your PATH (`ffmpeg -filters | grep ass` should list it). The Whisper model downloads once on first run.

## Use

```
python autoclipper.py talk.mp4 --clips 5 --out clips/
python autoclipper.py talk.mp4 --clips 8 --min 25 --max 60 --layout crop --style box
```

Options: `--clips N`, `--min/--max` seconds, `--model tiny.en|base.en|small.en`, `--layout blur|crop`, `--style yellow|green|pink|box`.
Outputs: `clipN.mp4`, `clipN.ass` (editable captions) and `report.json` (times, scores, text).

## Limits (honest)

- English only for now (the Whisper model is `.en`). Change `--model` and the `language` argument to try other languages.
- Highlight picking is a heuristic. It finds quotable, lively passages. It does not understand humor or visuals, so check the clips.
- Layout is blurred-background fit or center crop. No face tracking yet.
- Whisper can mishear words. Edit the `.ass` file and re-render if needed.

## License

MIT. Use the clips you make however you like, but only cut videos you have the rights to use.
