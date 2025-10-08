import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import register_keras_serializable

@register_keras_serializable()
class L2Norm(layers.Layer):
    def call(self, inputs):
        return tf.math.l2_normalize(inputs, axis=1)

def MobileFaceNet(input_shape=(112, 112, 3), embedding_size=128):
    inputs = layers.Input(shape=input_shape)

    # Block awal
    x = layers.Conv2D(64, (3, 3), strides=2, padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.PReLU()(x)

    # Depthwise Separable Convolutions
    for filters in [64, 128, 128, 256]:
        x = layers.DepthwiseConv2D((3, 3), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.PReLU()(x)
        x = layers.Conv2D(filters, (1, 1), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.PReLU()(x)

    # Global pooling
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(embedding_size)(x)
    x = L2Norm()(x)

    model = models.Model(inputs, x, name="MobileFaceNet")
    return model


# import tensorflow as tf
# from tensorflow.keras import layers, models
# from tensorflow.keras.utils import register_keras_serializable

# @register_keras_serializable()
# class L2Norm(layers.Layer):
#     def call(self, inputs):
#         return tf.math.l2_normalize(inputs, axis=1)

# def MobileFaceNet_NoBN_v2(input_shape=(112, 112, 3), embedding_size=128):
#     inputs = layers.Input(shape=input_shape)

#     # Block awal: SAME padding → diganti ZeroPadding2D + VALID
#     x = layers.ZeroPadding2D(padding=1)(inputs)
#     x = layers.Conv2D(64, (3, 3), strides=2, padding="valid", activation=None)(x)
#     x = layers.PReLU()(x)

#     # Depthwise Separable Convolutions tanpa BN
#     for filters in [64, 128, 128, 256]:
#         # Depthwise conv
#         x = layers.ZeroPadding2D(padding=1)(x)
#         x = layers.DepthwiseConv2D((3, 3), strides=1, padding="valid", activation=None)(x)
#         x = layers.PReLU()(x)

#         # Pointwise conv
#         x = layers.Conv2D(filters, (1, 1), strides=1, padding="valid", activation=None)(x)
#         x = layers.PReLU()(x)

#     # Global pooling
#     x = layers.GlobalAveragePooling2D()(x)
#     x = layers.Dense(embedding_size, activation=None)(x)
#     x = L2Norm()(x)

#     model = models.Model(inputs, x, name="MobileFaceNet_NoBN_v2")
#     return model

