from setuptools import setup, find_packages
from distutils.util import convert_path

setup(name = "binaryorbits",
    version = 0.1,
    description = "Gaia DR4 astrometric and joint astrometric+spectroscopic orbit fitting",
    author = "Dom Rowan",
    author_email = "",
    url = "https://github.com/dmrowan/binaryorbits",
    packages = find_packages(include=['binaryorbits', 'binaryorbits.*']),
    include_package_data = True,
    classifiers=[
      'Intended Audience :: Science/Research',
      'Operating System :: OS Independent',
      'Programming Language :: Python :: 3',
      'License :: OSI Approved :: MIT License',
      'Topic :: Scientific/Engineering :: Astronomy'
      ],
    zip_safe=False,
    python_requires=">=3.7",
    install_requires=["arviz", "astropy", "corner", "emcee", "gaiamock", "matplotlib", "numba", "numpy", "pandas", "requests"]
)
