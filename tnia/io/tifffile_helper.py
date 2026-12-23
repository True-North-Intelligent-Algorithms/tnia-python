import numpy as np
import tifffile
from tifffile import TiffFile
from tifffile.tifffile import imagej_description_metadata

def open_ij3D(filename):
    """ open imagej 3D image and read spacings from meta data

    Args:
        filename (string): Full locaton of file to open

    Returns:
        [numpy array, float, float, float]: returns numpy array with data and x, y and z voxel size
    """
    tif = TiffFile(filename)
    tags = tif.pages[0].tags
    x_resolution = tags['XResolution'].value
    y_resolution = tags['YResolution'].value

    x_size = x_resolution[1]/x_resolution[0]
    y_size = y_resolution[1]/y_resolution[0]

    ij_description = tags['ImageDescription'].value
    ij_description_metadata = imagej_description_metadata(ij_description)
    z_size=ij_description_metadata['spacing']

    return tif.asarray(), x_size, y_size, z_size


def save_zcyx(file_name, img):
    """ save zcyx file with imagej metadata and convenient defaults (set composite mode truje)

    Args:
        file_name:
        img: numpy array containing contiguous image data in zcyx order
    """
    tifffile.imwrite(file_name, img, imagej=True, metadata={'axes': 'ZCYX', 'mode':'composite'})


def open_ij_channels(filename):
    """ open a 2D multichannel ImageJ tif as (C, Y, X), and the colour of each channel

    Also opens channels that were saved as RGB, one channel per slice (see nd.ndutil.rgb_slices_to_channels).

    Args:
        filename (string): Full location of file to open

    Returns:
        [numpy array, list]: (C, Y, X) channels, and the (r, g, b) colour of each (None if the file has no colours)
    """
    with TiffFile(filename) as tif:
        series = tif.series[0]
        img = series.asarray()
        luts = (tif.imagej_metadata or {}).get('LUTs')

    if series.axes.endswith('S'):
        from tnia.nd.ndutil import rgb_slices_to_channels
        return rgb_slices_to_channels(img)

    colors = [tuple(int(v) for v in lut[:, -1]) for lut in luts] if luts is not None else None
    return img, colors


def save_cyx(file_name, img, colors=None):
    """ save (C, Y, X) as an ImageJ composite, each channel in its colour

    Args:
        file_name (string): Full location of file to save
        img (numpy array): (C, Y, X)
        colors (list, optional): (r, g, b) colour of each channel. Defaults to None (ImageJ's own).
    """
    metadata = {'axes': 'CYX', 'mode': 'composite'}
    if colors is not None:
        ramp = np.arange(256) / 255
        metadata['LUTs'] = [np.round(np.outer(c, ramp)).astype(np.uint8) for c in colors]
    tifffile.imwrite(file_name, img, imagej=True, metadata=metadata)

