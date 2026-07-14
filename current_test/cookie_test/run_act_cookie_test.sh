#!/usr/bin/env bash
# act_cookie 評測 + 夾爪電流監督層（T_high=3.0，超限鎖存並記錄 CSV）
# 事件記錄輸出於本資料夾 grasp_events_<時間戳>.csv
set -euo pipefail

source /home/user/miniforge3/etc/profile.d/conda.sh
conda activate lerobot
cd /home/user/lerobot

python current_test/cookie_test/grasp_supervisor.py \
  --t-high 3.0 \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=my_awesome_follower_arm \
  --robot.cameras='{
      top: {
          type: opencv,
          index_or_path: "/dev/video6",
          width: 640,
          height: 480,
          fps: 30,
          fourcc: "UYUV"
      },
      wrist: {
          type: opencv,
          index_or_path: "/dev/video8",
          width: 640,
          height: 480,
          fps: 30,
          fourcc: "MJPG"
      },
      side: {
          type: opencv,
          index_or_path: "/dev/video0",
          width: 640,
          height: 480,
          fps: 30,
          fourcc: "MJPG"
      }
  }' \
  --policy.path=/home/user/lerobot/vla_models/act_cookie/140000/pretrained_model \
  --dataset.repo_id=user/eval_cookie \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=my_awesome_leader_arm \
  --display_data=true \
  --dataset.single_task="Pick up the wafer cookie." \
  --dataset.num_episodes=10 \
  --dataset.push_to_hub=False \
  --dataset.reset_time_s=8 \
  --dataset.vcodec=auto \
  --dataset.encoder_threads=2 \
  --dataset.streaming_encoding=true \
  --dataset.episode_time_s=300 \
  --dataset.current=true
