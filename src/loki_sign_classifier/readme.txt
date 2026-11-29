loki_sign_classifier - Lab 6 sign classifier (SIFT + bag of visual words + RBF SVM)

Labels: 0 empty wall, 1 left, 2 right, 3 do not enter, 4 stop, 5 goal.

ROS 2 node
  colcon build --packages-select loki_sign_classifier && source install/setup.zsh
  ros2 launch loki_sign_classifier classify_sign.launch.py
    args: image_topic:=/image_raw/compressed  model_path:=<pkl, default installed model>
          max_rate:=5.0 (Hz, 0 = every frame)  vote_window:=10 (1 = no smoothing)
  Subscribes: <image_topic> (sensor_msgs/CompressedImage)
  Publishes:  /sign_label_raw (std_msgs/Int32) per-frame prediction
              /sign_label     (std_msgs/Int32) majority vote of the last vote_window frames
  Python deps: scikit-learn (same version the model was pickled with, 1.9.1), joblib, opencv, numpy.

Grader (Lab 6 part 1), run from this directory:
  python model_grader.py --data_path data/2026F_imgs
