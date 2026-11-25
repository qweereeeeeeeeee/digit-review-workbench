"""Print a reproducible, untrained example of image-patch self-attention."""
import argparse
import json

import numpy as np
from PIL import Image

from desklens.perception import normalize


def attention(image):
    # Average RGB in four image patches. A fixed linear map embeds each patch.
    rgb=np.asarray(image.resize((2,2),Image.Resampling.BOX),dtype=float).reshape(4,3)/255
    embedding=rgb @ np.array([[1,0,0,1],[0,1,0,1],[0,0,1,1]])
    position=np.array([[0,0,0,0],[0,1,0,0],[1,0,0,0],[1,1,0,0]])
    tokens=embedding+position
    # Identity query/key/value projections make each weight directly inspectable.
    logits=tokens @ tokens.T / np.sqrt(tokens.shape[1])
    exp=np.exp(logits-logits.max(axis=1,keepdims=True))
    weights=exp/exp.sum(axis=1,keepdims=True)
    return dict(patch_order=['top_left','top_right','bottom_left','bottom_right'],
                embeddings=embedding.tolist(),positions=position.tolist(),
                attention=weights.tolist(),context=(weights@tokens).tolist())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo')
    print(json.dumps(attention(normalize(parser.parse_args().photo)),indent=2))
