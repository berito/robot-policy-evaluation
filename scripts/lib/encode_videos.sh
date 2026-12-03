#!/bin/bash
# encode_videos.sh SELECTION_JSON DEST_DIR PREFIX CHECK_TXT
# Re-encodes the selected rollout videos (H.264, yuv420p, CRF 28), builds a 2x2 montage when two
# successes and two failures exist, and writes an ffprobe report of every output file.
source "$(dirname "$0")/../../env.sh"; source "$PROJ/scripts/lib/common.sh"
SEL="$1"; DEST="$2"; PFX="$3"; CHECK="$4"; mkdir -p "$DEST"
mapfile -t ROWS < <("$PY" -c "
import json,os,sys
d=json.load(open(sys.argv[1]))
for kind in ('success','failure'):
    for i,e in enumerate(d[kind][:2]):
        print(kind, i+1, os.path.join(os.environ['PROJ'], e['video']), e.get('task') or '-',
              os.path.basename(e.get('run') or '-'), e.get('episode_ix', '-'), e.get('max_reward', '-'))
" "$SEL")
OUTS=()
for r in "${ROWS[@]}"; do
  read -r KIND I SRC TASK SEED EP MR <<< "$r"
  DST="$DEST/${PFX}_${KIND}_${I}.mp4"
  run ffmpeg -y -loglevel error -i "$SRC" -vf "scale=w='if(lt(iw,256),iw*4,iw)':h=-2:flags=neighbor" -c:v libx264 -preset veryslow -crf 28 -pix_fmt yuv420p -movflags +faststart -an "$DST" || exit 1
  echo "${DST#$PROJ/} <- ${SRC#$PROJ/} (task $TASK, $SEED, episode $EP, max_reward $MR)" >> "$DEST/${PFX}_sources.txt.tmp"
  OUTS+=("$DST")
done
mv -f "$DEST/${PFX}_sources.txt.tmp" "$DEST/${PFX}_sources.txt" 2>/dev/null
if [ ${#OUTS[@]} -eq 4 ]; then
  MAXD=$(for f in "${OUTS[@]}"; do ffprobe -v error -show_entries format=duration -of csv=p=0 "$f"; done | sort -g | tail -1)
  # Top row: successes, bottom row: failures. Shorter clips hold their last frame.
  run ffmpeg -y -loglevel error -i "${OUTS[0]}" -i "${OUTS[1]}" -i "${OUTS[2]}" -i "${OUTS[3]}" -filter_complex \
    "[0:v]scale=320:-2,tpad=stop=-1:stop_mode=clone[a];[1:v]scale=320:-2,tpad=stop=-1:stop_mode=clone[b];[2:v]scale=320:-2,tpad=stop=-1:stop_mode=clone[c];[3:v]scale=320:-2,tpad=stop=-1:stop_mode=clone[d];[a][b][c][d]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0:shortest=0,trim=duration=${MAXD}[v]" \
    -map "[v]" -c:v libx264 -preset veryslow -crf 30 -pix_fmt yuv420p -movflags +faststart "$DEST/${PFX}_montage.mp4" \
    && OUTS+=("$DEST/${PFX}_montage.mp4")
fi
{
  echo "ffprobe check, $(date '+%F %T')"
  for f in "${OUTS[@]}"; do
    INFO=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration,size -of compact=p=0:nk=0 "$f" 2>&1)
    DEC=$(ffmpeg -v error -i "$f" -f null - 2>&1 | head -3)
    echo "$(basename "$f"): $INFO | full decode: ${DEC:-ok}"
  done
} > "$CHECK.tmp" && mv -f "$CHECK.tmp" "$CHECK"
cat "$CHECK"
[ ${#OUTS[@]} -ge 1 ]
