import tensorflow as tf
import keras


class SASRecEmbedding(keras.layers.Layer):
    """
    Sửa lỗi assign: Sử dụng phương pháp toán học để triệt tiêu index 0
    mà không can thiệp vào giá trị biến Variable trong lúc call.
    """

    def __init__(self, vocab_size, num_units, zero_pad=True, scale=True, **kwargs):
        super(SASRecEmbedding, self).__init__(**kwargs)
        self.vocab_size = vocab_size
        self.num_units = num_units
        self.zero_pad = zero_pad
        self.scale = scale

    def build(self, input_shape):
        self.embeddings = self.add_weight(
            name="weights",
            shape=[self.vocab_size, self.num_units],
            initializer=tf.keras.initializers.TruncatedNormal(
                stddev=self.num_units**-0.5
            ),
        )
        super(SASRecEmbedding, self).build(input_shape)

    def call(self, inputs):
        # Thay vì assign, ta tạo một bản sao hoặc dùng tf.where để triệt tiêu dòng 0
        weights = self.embeddings
        if self.zero_pad:
            # Tạo mask: 0 cho index 0, 1 cho các index còn lại
            mask = tf.concat(
                [
                    tf.zeros([1, self.num_units]),
                    tf.ones([self.vocab_size - 1, self.num_units]),
                ],
                axis=0,
            )
            weights = weights * mask

        lookup = tf.nn.embedding_lookup(weights, inputs)
        if self.scale:
            lookup = lookup * (self.num_units**0.5)
        return lookup


class MultiHeadAttention(keras.layers.Layer):
    """
    Sửa lỗi Broadcast Mask: Đảm bảo mask tương thích với 4D tensor bên trong MHA.
    """

    def __init__(self, num_units, num_heads, dropout_rate, causality=False, **kwargs):
        super(MultiHeadAttention, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.num_units = num_units
        self.causality = causality

        self.mha = keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=num_units // num_heads
        )
        self.dropout = keras.layers.Dropout(dropout_rate)
        self.layernorm = keras.layers.LayerNormalization(epsilon=1e-8)

    def call(self, queries, keys, padding_mask=None, training=None):
        # 1. Khởi tạo mask cơ bản (Causality)
        combined_mask = None
        if self.causality:
            seq_len = tf.shape(queries)[1]
            combined_mask = tf.linalg.band_part(
                tf.ones((seq_len, seq_len), dtype=tf.bool), -1, 0
            )

        # 2. Xử lý Padding Mask và ép kiểu Boolean
        if padding_mask is not None:
            padding_mask = tf.cast(padding_mask, tf.bool)  # (batch, seq_k)
            # Mở rộng để broadcast với (batch, heads, seq_q, seq_k)
            padding_mask = padding_mask[:, tf.newaxis, tf.newaxis, :]

            if combined_mask is not None:
                combined_mask = combined_mask & padding_mask
            else:
                combined_mask = padding_mask

        # 3. MHA trong TF2 nhận mask shape (batch, query_seq, key_seq) hoặc 4D
        attn_output = self.mha(
            query=queries,
            value=keys,
            key=keys,
            attention_mask=combined_mask,
            training=training,
        )

        attn_output = self.dropout(attn_output, training=training)
        return self.layernorm(queries + attn_output)


class PointWiseFeedForward(keras.layers.Layer):
    """Giữ nguyên cấu trúc đạt 9.5/10 của bạn."""

    def __init__(self, num_units, dropout_rate, **kwargs):
        super(PointWiseFeedForward, self).__init__(**kwargs)
        self.conv1 = keras.layers.Conv1D(
            filters=num_units[0], kernel_size=1, activation="relu"
        )
        self.conv2 = keras.layers.Conv1D(filters=num_units[1], kernel_size=1)
        self.dropout = keras.layers.Dropout(dropout_rate)
        self.layernorm = keras.layers.LayerNormalization(epsilon=1e-8)

    def call(self, inputs, training=None):
        x = self.conv1(inputs)
        x = self.dropout(x, training=training)
        x = self.conv2(x)
        x = self.dropout(x, training=training)
        return self.layernorm(inputs + x)
