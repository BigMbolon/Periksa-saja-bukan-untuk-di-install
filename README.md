# reels-agent

Edit, (re)generate dan auto-post Reels ke Facebook Page, dirancang untuk dijalankan AI agent.

## Instalasi
1. Pasang FFmpeg 5+ (ffmpeg & ffprobe harus ada di PATH)
2. `pip install -r requirements.txt`
3. Salin `.env.example` menjadi `.env`, isi key yang Anda punya (semua opsional)
4. `python reels_agent.py doctor`

## Alur kerja
```
python reels_agent.py init-spec > spec.json
python reels_agent.py render spec.json
python reels_agent.py regenerate <nama> --set captions.font_size=90
python reels_agent.py post --project <nama>            # dry-run
python reels_agent.py post --project <nama> --confirm  # publish
```
Bagian spec bersifat opsional: hanya fitur yang tertulis di spec yang dijalankan.
Jalankan `python reels_agent.py --help` untuk daftar semua perintah.

## Catatan
- Posting hanya berjalan dengan `--confirm`; ada batas harian lokal (FB_MAX_POSTS_PER_DAY).
- Beri label konten AI bila memakai Kling/ElevenLabs.
- Hapus objek hanya untuk area statis.
