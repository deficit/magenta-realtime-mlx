import os
import sys
import numpy as np
import sentencepiece as sentencepiece_processor

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

from magenta_rt import asset

def main():
    prompt_text = sys.argv[1]
    vocab_path = asset.fetch('vocabularies/musiccoca_mv212f_vocab.model')
    sp = sentencepiece_processor.SentencePieceProcessor()
    sp.Load(vocab_path)
    
    labels = sp.EncodeAsIds(prompt_text.lower())
    print(",".join(map(str, labels)))

if __name__ == "__main__":
    main()
