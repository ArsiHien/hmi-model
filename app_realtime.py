import os
import cv2
import mediapipe as mp
import numpy as np
import torch
import gradio as gr
from configs import Config
from tgcn_model import GCN_muti_att
from sign_dataset import Sign_Dataset

# =============================
# 1. MediaPipe setup
# =============================
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def extract_keypoints(results):
    """Extract 55 keypoints (13 pose, 21 lh, 21 rh) as a (55, 2) array."""
    # Mapping from new index (0-12) to MediaPipe index
    pose_map = {
        0: 0,           # Nose
        1: (11, 12),    # Neck
        2: 12,          # RShoulder
        3: 14,          # RElbow
        4: 16,          # RWrist
        5: 11,          # LShoulder
        6: 13,          # LElbow
        7: 15,          # LWrist
        8: (23, 24),    # MidHip
        9: 2,           # REye
        10: 5,          # LEye
        11: 8,          # REar
        12: 7,          # LEar
    }

    pose_keypoints = np.zeros((13, 2))
    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        for i, mediapipe_idx in pose_map.items():
            if isinstance(mediapipe_idx, int):
                if len(landmarks) > mediapipe_idx:
                    pose_keypoints[i] = [2 * (landmarks[mediapipe_idx].x - 0.5), 2 * (landmarks[mediapipe_idx].y - 0.5)]
            else:
                if len(landmarks) > mediapipe_idx[0] and len(landmarks) > mediapipe_idx[1]:
                    p1 = landmarks[mediapipe_idx[0]]
                    p2 = landmarks[mediapipe_idx[1]]
                    pose_keypoints[i] = [2 * (((p1.x + p2.x) / 2) - 0.5), 2 * (((p1.y + p2.y) / 2) - 0.5)]

    lh = np.array([[2 * (res.x - 0.5), 2 * (res.y - 0.5)] for res in results.left_hand_landmarks.landmark]) if results.left_hand_landmarks else np.zeros((21, 2))
    rh = np.array([[2 * (res.x - 0.5), 2 * (res.y - 0.5)] for res in results.right_hand_landmarks.landmark]) if results.right_hand_landmarks else np.zeros((21, 2))

    return np.concatenate([pose_keypoints, lh, rh])


# =============================
# 2. Load trained model
# =============================
root = '/home/ndhien/dev/vnu/hmi/WLASL'
trained_on = 'asl100'
checkpoint_path = os.path.join(root, f'code/TGCN/archived/{trained_on}/ckpt.pth')
config_file = os.path.join(root, f'code/TGCN/archived/{trained_on}/{trained_on}.ini')
split_file = os.path.join(root, 'data/splits/{}.json'.format(trained_on))
pose_data_root = os.path.join(root, 'data/pose_per_individual_videos')

configs = Config(config_file)
num_samples = configs.num_samples
hidden_size = configs.hidden_size
drop_p = configs.drop_p
num_stages = configs.num_stages

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = GCN_muti_att(
    input_feature=num_samples * 2,
    hidden_feature=hidden_size,
    num_class=int(trained_on[3:]),
    p_dropout=drop_p,
    num_stage=num_stages
).to(device)

print("🔄 Loading model weights...")
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint)
model.eval()
print("✅ Model loaded!")

# =============================
# 3. Load labels
# =============================
train_dataset = Sign_Dataset(index_file_path=split_file, split=['train', 'val'], pose_root=pose_data_root,
                                 img_transforms=None, video_transforms=None, num_samples=num_samples)
CLASS_LABELS = train_dataset.label_encoder.classes_

# =============================
# 4. Realtime prediction logic
# =============================
sequence = []
SEQ_LEN = num_samples
last_frame = np.zeros((480, 640, 3), dtype=np.uint8)
last_probs = {}

def predict_sign_from_frame(frame):
    """Receive frame, run MediaPipe + model inference, return annotated frame and probabilities."""
    global sequence, last_frame, last_probs

    if frame is None:
        return last_frame, last_probs, last_frame

    annotated_image = frame.copy()
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    with mp_holistic.Holistic(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        results = holistic.process(image)

        keypoints = extract_keypoints(results)
        if not sequence:
            sequence = [keypoints] * SEQ_LEN
        else:
            sequence.append(keypoints)
            sequence = sequence[-SEQ_LEN:]

        probs = {}
        if len(sequence) == SEQ_LEN:
            X = np.array(sequence).transpose(1, 2, 0).reshape(55, -1)
            X = torch.from_numpy(X).unsqueeze(0).to(device, dtype=torch.float32)

            with torch.no_grad():
                output = model(X)
                probabilities = torch.nn.functional.softmax(output, dim=1)[0]
                for i, prob in enumerate(probabilities):
                    probs[CLASS_LABELS[i]] = f"{prob.item():.4f}"
                last_probs = probs

        # Draw keypoints
        drawing_spec = mp_drawing.DrawingSpec(thickness=2, circle_radius=2)
        mp_drawing.draw_landmarks(
            annotated_image, 
            results.pose_landmarks, 
            mp_holistic.POSE_CONNECTIONS, 
            landmark_drawing_spec=drawing_spec,
            connection_drawing_spec=drawing_spec
        )
        mp_drawing.draw_landmarks(
            annotated_image, 
            results.left_hand_landmarks, 
            mp_holistic.HAND_CONNECTIONS, 
            landmark_drawing_spec=drawing_spec,
            connection_drawing_spec=drawing_spec
        )
        mp_drawing.draw_landmarks(
            annotated_image, 
            results.right_hand_landmarks, 
            mp_holistic.HAND_CONNECTIONS, 
            landmark_drawing_spec=drawing_spec,
            connection_drawing_spec=drawing_spec
        )

        last_frame = annotated_image

    return annotated_image, last_probs


# =============================
# 5. Gradio interface
# =============================
demo = gr.Interface(
    fn=predict_sign_from_frame,
    inputs=gr.Image(sources="webcam", streaming=True),
    outputs=[
        gr.Image(label="Pose Estimation"),
        gr.Label(num_top_classes=10)
    ],
    live=True,
    title="🧠 Sign Language Recognition Realtime",
    description="Realtime sign language recognition using MediaPipe + GCN_muti_att model. Showing top 10 predictions."
)

if __name__ == "__main__":
    demo.launch(debug=True, share=False)
