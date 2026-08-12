from setuptools import find_packages, setup


setup(
    name="fair-esm",
    version="2.0.0",
    description="Patched fair-esm 2.0.0 vendored for Python 3.12 compatibility",
    packages=find_packages(),
    include_package_data=True,
)
