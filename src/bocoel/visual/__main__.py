# Copyright (c) BoCoEL Authors - All Rights Reserved

import numpy as np

from .launch import main
from .reducers import PCAReducer

if __name__ == "__main__":
    processor = PCAReducer()
    main(debug=True, X=np.random.rand(100, 512) * 100, reducer=processor)
