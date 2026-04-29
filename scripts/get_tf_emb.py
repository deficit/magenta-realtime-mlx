import os
import sys
import numpy as np
import tensorflow as tf

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

from magenta_rt import asset, utils

def main():
    ids_str = sys.argv[1]
    output_path = sys.argv[2]
    
    ids = list(map(int, ids_str.split(',')))
    
    max_text_length = 128
    target_sos_id = 1
    
    labels = ids[: max_text_length - 1]
    num_tokens = len(labels)
    
    ids = [target_sos_id] + labels
    num_tokens += 1
    
    ids = ids + [0] * (max_text_length - len(ids))
    ids = np.array(ids, dtype=np.int32)
    ids = tf.reshape(ids, (1, -1))
    
    paddings = 1.0 - tf.sequence_mask(
        num_tokens, maxlen=max_text_length, dtype=tf.float32
    )
    paddings = tf.reshape(paddings, (1, -1))
    
    encoder_path = asset.fetch('savedmodels/musiccoca_mv212f_cpu_novocab', is_dir=True)
    model = utils.load_model_cached('tf', encoder_path)
    
    emb_text = lambda x, y: model.signatures['embed_text'](
        inputs_0=x, inputs_0_1=y
    )['contrastive_txt_embed']
    
    with tf.device('/cpu:0'):
        embedding = emb_text(ids, paddings).numpy()[0]
        
    np.save(output_path, embedding)
    print(f"Saved embedding to {output_path}")

if __name__ == "__main__":
    main()
