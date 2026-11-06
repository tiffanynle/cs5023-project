import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'project'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
	(os.path.join('share', package_name, 'launch'), glob('launch/*')),
	(os.path.join('share', package_name, 'worlds'), glob('worlds/*')),
	(os.path.join('share', package_name, 'models'), glob('models/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='le0094',
    maintainer_email='78166162+tiffanynle@users.noreply.github.com',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'halt_node = project.halt_collisions:main',
            'avoid_node = project.avoid_sym:main',
            'seen_memory_node = project.seen_memory:main',
            'path_planning_node = project.path_planning:main',
            'robot_controller_node = project.controller:main',
            'ultralytics_node = project.ultralytics:main'
        ],
    },
)
