# youtube-tools

YouTube automation: transcript merger, AI chapter generator (Whisper + Gemini), playlist downloader, AI summarizer.

## Scripts

| Script | Description |
|--------|-------------|
| `chaptermaker.py` | Auto-generates YouTube chapter timestamps from a video — transcribes with Whisper, then uses Gemini AI to identify topic breaks. **Written manually.** |
| `youtube_transcript_merger.py` | Downloads and merges transcripts from multiple YouTube videos into a single document |
| `wk-youtube-summ.py` | Downloads a video transcript and summarises it using Gemini AI |
| `yt-summ-sin-whisper.py` | Summarises YouTube videos using transcript API (no local Whisper required) |
| `youtube_description.py` | Generates an SEO-optimised YouTube video description using AI given a title and topic |
| `youtube_playlist_downloader.py` | Downloads all videos from a YouTube playlist via yt-dlp |
| `yt-dlpsubs.py` | Downloads videos with embedded subtitles/captions using yt-dlp |
| `pruebyttranscriptapi.py` | Test/debug script for the YouTube Transcript API |

## Prerequisites

- Python 3.9+
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) installed: `pip install yt-dlp`
- FFmpeg (for video processing): `ffmpeg -version`
- Gemini API key or OpenAI API key for summarisation

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in GEMINI_API_KEY, YOUTUBE_API_KEY
```

## Usage

```bash
# Chapter timestamps for a video file you already have
python chaptermaker.py --input video.mp4 --output chapters.txt

# Summarise today's videos from the channels you follow
python wk-youtube-summ.py
python yt-summ-sin-whisper.py          # captions only, no Whisper

# Download a full playlist and clean up its audio
python youtube_playlist_downloader.py "https://youtube.com/playlist?list=PLAYLIST_ID"

# Merge the transcripts of several videos (needs WEBSHARE_PROXY_URL)
python youtube_transcript_merger.py --urls URL1 URL2 --output merged.txt

# Captions of one video as plain text
python yt-dlpsubs.py --url "https://youtube.com/watch?v=VIDEO_ID" --save captions.txt

# Description from a script
python youtube_description.py script.txt --keyword "crypto" --title "Best Crypto 2025"
```

## Built with

Python · OpenAI Whisper · Gemini API · yt-dlp · YouTube Transcript API  
AI-assisted development (Claude, GitHub Copilot) — architecture, requirements, QA validation and debugging by me. `chaptermaker.py` written manually.

## License

[MIT](LICENSE). `youtube_playlist_downloader.py` can use `pedalboard`, which is GPL-3.0: if you distribute a program that includes it, the whole program follows the GPL.
