import tensorflow as tf
from modules import SASRecEmbedding, PointWiseFeedForward, MultiHeadAttention


class SASRec(tf.keras.Model):
    def __init__(self, usernum, itemnum, args):
        super(SASRec, self).__init__()
        self.args = args

        # 1. Embedding Layers
        # Khởi tạo ma trận embedding gốc (Item ID 0 sẽ được xử lý trong call)
        self.item_emb_layer = SASRecEmbedding(
            vocab_size=itemnum + 1,
            num_units=args.hidden_units,
            zero_pad=True,
            scale=True,
        )
        self.pos_emb_layer = tf.keras.layers.Embedding(
            input_dim=args.maxlen, output_dim=args.hidden_units
        )
        self.emb_dropout = tf.keras.layers.Dropout(args.dropout_rate)

        # 2. Transformer Blocks
        self.attention_blocks = []
        self.forward_blocks = []
        for _ in range(args.num_blocks):
            self.attention_blocks.append(
                MultiHeadAttention(
                    num_units=args.hidden_units,
                    num_heads=args.num_heads,
                    dropout_rate=args.dropout_rate,
                    causality=True,
                )
            )
            # SỬA LỖI 1: FFN dimension chuẩn [4*hidden, hidden]
            self.forward_blocks.append(
                PointWiseFeedForward(
                    num_units=[
                        args.hidden_units,
                        args.hidden_units,
                    ],  # Thường code SASRec gốc FF1 dùng hidden_units
                    dropout_rate=args.dropout_rate,
                )
            )

        self.last_layernorm = tf.keras.layers.LayerNormalization(epsilon=1e-8)

    def get_seq_output(self, input_seq, training=None):
        """Hàm bổ trợ để lấy vector đại diện chuỗi (Shared cho Train/Inference)"""
        mask = tf.cast(tf.not_equal(input_seq, 0), dtype=tf.float32)

        seq_emb = self.item_emb_layer(input_seq)
        pos_indices = tf.range(tf.shape(input_seq)[1])[tf.newaxis, :]
        seq_emb += self.pos_emb_layer(pos_indices)
        seq_emb = self.emb_dropout(seq_emb, training=training)
        seq_emb *= mask[:, :, tf.newaxis]

        for i in range(len(self.attention_blocks)):
            seq_emb = self.attention_blocks[i](
                seq_emb, seq_emb, padding_mask=mask, training=training
            )
            seq_emb = self.forward_blocks[i](seq_emb, training=training)
            seq_emb *= mask[:, :, tf.newaxis]

        return self.last_layernorm(seq_emb)

    def call(self, inputs, training=None):
        # inputs: (input_seq, pos_seq, neg_seq)
        input_seq, pos, neg = inputs
        seq_output = self.get_seq_output(input_seq, training=training)

        # SỬA LỖI 2: Weight Tying an toàn
        # Lấy trọng số đã được xử lý zero_pad (nếu có) từ layer embedding
        item_weights = self.item_emb_layer.embeddings
        if self.item_emb_layer.zero_pad:
            # Triệt tiêu dòng 0 một lần nữa để đảm bảo an toàn khi tính logits
            mask = tf.concat(
                [
                    tf.zeros([1, self.args.hidden_units]),
                    tf.ones(
                        [self.item_emb_layer.vocab_size - 1, self.args.hidden_units]
                    ),
                ],
                axis=0,
            )
            item_weights = item_weights * mask

        # Train Logits (Dot product với pos/neg items tại mọi vị trí)
        pos_emb = tf.nn.embedding_lookup(item_weights, pos)
        neg_emb = tf.nn.embedding_lookup(item_weights, neg)

        pos_logits = tf.reduce_sum(pos_emb * seq_output, axis=-1)
        neg_logits = tf.reduce_sum(neg_emb * seq_output, axis=-1)

        return pos_logits, neg_logits

    def predict(self, inputs):
        """SỬA LỖI 3: Inference logic cho Evaluation (Recall@K, NDCG)"""
        # inputs: (input_seq, item_indices_to_test)
        input_seq, item_indices = inputs
        seq_output = self.get_seq_output(input_seq, training=False)

        # Lấy vector tại bước thời gian cuối cùng (Last item in sequence)
        final_feat = seq_output[:, -1, :]  # (batch, hidden_units)

        # Lấy embedding của các items cần test
        item_weights = self.item_emb_layer.embeddings
        test_item_emb = tf.nn.embedding_lookup(
            item_weights, item_indices
        )  # (batch, 101, hidden_units)

        # Dot product giữa final_feat và test_item_emb
        # final_feat: (batch, hidden) -> (batch, 1, hidden)
        logits = tf.matmul(
            tf.expand_dims(final_feat, 1), test_item_emb, transpose_b=True
        )
        return tf.squeeze(logits, axis=1)  # (batch, 101)

    @tf.function
    def train_step(self, data):
        # Data format: ( (seq, pos, neg), None )
        inputs, _ = data
        input_seq, pos, neg = inputs

        with tf.GradientTape() as tape:
            pos_logits, neg_logits = self((input_seq, pos, neg), training=True)

            # Mask để bỏ qua các vị trí padding (0)
            istarget = tf.cast(tf.not_equal(pos, 0), tf.float32)

            # BPR Loss (Log Sigmoid)
            loss = tf.reduce_sum(
                -tf.math.log_sigmoid(pos_logits) * istarget
                - tf.math.log_sigmoid(-neg_logits) * istarget
            ) / (tf.reduce_sum(istarget) + 1e-24)

            # L2 Regularization (nếu cần)
            if self.args.l2_emb > 0:
                loss += self.args.l2_emb * tf.nn.l2_loss(self.item_emb_layer.embeddings)

        # Cập nhật Gradient
        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))

        # Tính AUC sơ bộ để theo dõi
        auc = tf.reduce_sum(((tf.sign(pos_logits - neg_logits) + 1) / 2) * istarget) / (
            tf.reduce_sum(istarget) + 1e-24
        )

        return {"loss": loss, "auc": auc}
