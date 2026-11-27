# binaryorbits

Astrometric and joint astrometric+spectroscopic orbit fitting for Gaia DR4 epoch astrometry

## Installation

From git clone
```
pip install -e binaryorbits/
```

binaryorbits uses [gaiamock](https://github.com/kareemelbadry/gaiamock) for the astrometric model. It is installed from PyPI as a dependency (`pip install gaiamock`). The synthetic example also needs gaiamock's scanning-law data: run `gaiamock-download`, or point `GAIAMOCK_DATA_DIR` at an existing directory containing `healpix_scans/`.
