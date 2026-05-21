import tensorflow as tf
import matplotlib.pyplot as plt

# ── Carrega os dados ──────────────────────────────────────
train_data = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset/train",
    image_size=(224, 224),
    batch_size=32
)

test_data = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset/test",
    image_size=(224, 224),
    batch_size=32
)


# Salva os nomes das classes antes de normalizar
class_names = train_data.class_names
print("Classes encontradas:", class_names)

# ── Normalização ──────────────────────────────────────────
normalization_layer = tf.keras.layers.Rescaling(1./255)
train_data = train_data.map(lambda x, y: (normalization_layer(x), y))
test_data  = test_data.map(lambda x, y: (normalization_layer(x), y))

# ── Modelo ────────────────────────────────────────────────
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ── Treino ────────────────────────────────────────────────
history = model.fit(
    train_data,
    epochs=10,
    validation_data=test_data
)

# ── Gráfico ───────────────────────────────────────────────
plt.plot(history.history['accuracy'], label='Treino')
plt.plot(history.history['val_accuracy'], label='Validação')
plt.title('Acurácia por epoch')
plt.legend()
plt.savefig("training_result.png")
plt.show()

# ── Salva o modelo ────────────────────────────────────────
model.save("pneumonia_model.h5")
print("✅ Modelo salvo em pneumonia_model.h5")