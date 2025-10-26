import math

from skimage.color import rgb2gray
from skimage.transform import resize
from sklearn.cluster import DBSCAN

import matplotlib.pyplot as plt
from matplotlib.image import imread

import numpy as np

from pathlib import Path
from os.path import join
from itertools import islice, cycle

class ImgArr(object):
    def __init__(self, path, scale_shape=None, postfix='.jpg', gray=True):
        self.gray = gray
        self.scale_shape = scale_shape
        self.postfix = postfix
        self.path = Path(path)
        if not self.path.is_dir():
            raise Exception("Expected directory path- found file; path should be a directory of images.")

        # file names arrive in non-deterministic order,
        # saved here map a vector to a file name.
        self.names = np.array([])

        self.arrs = None
        self.flat_arrs = None


        # Cluster the flattened arrays; store the labels here.
        self.cluster_labels = None

        self.read()
        self.flatten()

    def _process(self, path, convert_gray=False, rescale=None):
        # Assumed to be a color JPG
        im = imread(path)

        # convert to gray scale
        if convert_gray:
            im = rgb2gray(im)

        # resize
        if rescale:
            im = resize(im, self.scale_shape)

        # Add new axis before appending
        if len(im.shape) == 2:
            # grayscale
            im = im[np.newaxis, :]
        else:
            # color JPG shape
            im = im[np.newaxis, :, :, :]

        return im


    def read(self):
        for c in self.path.iterdir():
            if not c.is_file() or not c.name.endswith(self.postfix):
                continue
            name = join(self.path, c.name)
            im = self._process(name, self.gray, rescale=self.scale_shape)

            # Append to self.arrs
            if self.arrs is None:
                self.arrs = im
            else:
                self.arrs = np.concat((self.arrs, im))

            self.names = np.append(self.names, [name])

        if self.arrs is None:
            raise Exception(f'Found 0 images with "{self.postfix}"')


    def flatten(self):
        self.flat_arrs = self.arrs[0].flatten()[np.newaxis, : ]
        for _ in self.arrs[1:]:
            self.flat_arrs = np.concat((self.flat_arrs, _.flatten()[np.newaxis, : ]))

    def names_for_cluster_id(self, cluster_id):
        cluster = {}
        for (ix, (name, cid)) in enumerate(zip(self.names, self.cluster_labels)):
            if cluster_id == cid:
                cluster[name] = ix
        return cluster

    def idx_for_names(self, names):
        mapping = {}
        targets = set(names)
        for ix, name in enumerate(self.names):
            if name in targets:
                mapping[name] = ix
        return mapping

    def display_names(self, names, _plt, cols=6, figsize=(20, 15)):
        mapping = self.idx_for_names(names)
        rlen = len(mapping)
        rows = math.ceil(rlen / cols)
        _, xs = _plt.subplots(rows, cols, figsize=figsize)
        axes = xs.flatten()
        for (ax, (name, ix)) in zip(islice(cycle(axes), rlen), mapping.items()):
            ax.imshow(self.arrs[ix])
            ax.set(title=name)
            ax.axis('off')  # Hide axes
        # _plt.tight_layout()
        _plt.show()

    def display_cluster(self, cluster_id, _plt, cols=6):
        cluster = self.names_for_cluster_id(cluster_id)
        rlen = len(cluster)
        rows = math.ceil(rlen / cols)
        _, xs = _plt.subplots(rows, cols)
        axes = xs.flatten()
        for (ax, (name, ix)) in zip(islice(cycle(axes), rlen), cluster.items()):
            ax.imshow(self.arrs[ix])
            ax.set(title=name)
            ax.axis('off')  # Hide axes
        # _plt.tight_layout()
        _plt.show()

    def cluster(self, sk_cluster):
        # sk_cluster is a scikit-learn cluster class
        fit = sk_cluster.fit(self.flat_arrs)
        self.cluster_labels = fit.labels_
