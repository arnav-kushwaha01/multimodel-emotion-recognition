from models.audio_model import build_audio_model
from models.video_model import build_video_model
from models.text_model import build_text_model
from models.fusion_model import build_fusion_model
from config import *
import numpy as np
from tensorflow.keras.utils import to_categorical


# Dummy training data (replace with real features and labels)
audio_features = np.random.rand(100, 40)
video_features = np.random.randint(0, 2, size=(100, 5))
text_features = np.random.randint(0, 2, size=(100, 5))
y_labels = np.random.randint(0, 5, size=(100,))
y_onehot = to_categorical(y_labels, num_classes=5)

# Train audio model
audio_model = build_audio_model(40)
audio_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
audio_model.fit(audio_features, y_onehot, epochs=5, batch_size=8)
audio_model.save(AUDIO_MODEL_PATH)

# Train video model
video_model = build_video_model(5)
video_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
video_model.fit(video_features, y_onehot, epochs=5, batch_size=8)
video_model.save(VIDEO_MODEL_PATH)

# Train text model
text_model = build_text_model(5)
text_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
text_model.fit(text_features, y_onehot, epochs=5, batch_size=8)
text_model.save(TEXT_MODEL_PATH)

# Prepare fusion input
fusion_input = np.concatenate([audio_model.predict(audio_features),
                               video_model.predict(video_features),
                               text_model.predict(text_features)], axis=1)

# Train fusion model
fusion_model = build_fusion_model(fusion_input.shape[1])
fusion_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
fusion_model.fit(fusion_input, y_onehot, epochs=5, batch_size=8)
fusion_model.save(FUSION_MODEL_PATH)

print("✅ All models trained and saved to saved_models/")