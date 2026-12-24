from glob import glob

from setuptools import find_packages, setup

package_name = 'warehouse_brain'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.json') + glob('config/*.npz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Mohammed Ali',
    maintainer_email='266457374+alimzn42-del@users.noreply.github.com',
    description='Central brain node for the smart warehouse project',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'brain_node = warehouse_brain.brain_node:main',
        ],
    },
)
