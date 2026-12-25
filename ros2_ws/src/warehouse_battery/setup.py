from setuptools import find_packages, setup

package_name = 'warehouse_battery'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/battery.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Mohammed Ali',
    maintainer_email='266457374+alimzn42-del@users.noreply.github.com',
    description='Battery and charging node for the smart warehouse project',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'battery_node = warehouse_battery.battery_node:main',
        ],
    },
)
