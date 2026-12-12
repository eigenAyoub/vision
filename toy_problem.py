'''
taks:

1) First we load the nuScenes dataset (only the relatively small v1.0-mini split is needed, not the full dataset!). 

Please update the DATASET_DIR based on your needs or use the default value.

2) We only select the first sample using 'nusc.sample[0]' with 6x camera views in the nuScenes dataset.

3) We load the camera projection and intrinsic matrices and save them under the dictionary 'camera_matrices'.

4) We uniformly samply 100 random 3D points with depth range of [5,50], which we also visualize to see.

5) Now, your task is to implement a classical 3D-2D projection function, which will project the 
   3D points generated in step 4 to all of the 6 camera views. The CORRECT projection output is 
   also already present at the cell #8 output. To verify your algorithm, your points in 
   projected_points_all_cameras should hence be exactly the same.

6) There is also a BONUS TASK at the end, where you are invited to generate a birds-eye view using 
   the projected_points_all_cameras. You are free to choose the colors and BEV_resolution, take 
   whichever fits the best. We highly reccomend you to solve the BONUS TASK.
'''
from nuscenes.nuscenes import NuScenes
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
from pyquaternion import Quaternion

np.random.seed(42) 

DATASET_DIR = "data-v1"  # Update with your dataset directory
nusc = NuScenes(version='v1.0-mini', dataroot=DATASET_DIR, verbose=True)

sample = nusc.sample[0]   # all metadata of the first sample.

# sample keys  = ['token', 'timestamp', 'prev', 'next', 'scene_token', 'data', 'anns']

"""
In [41]: sample["data"]
Out[41]: 
{'RADAR_FRONT': '37091c75b9704e0daa829ba56dfa0906',
 'RADAR_FRONT_LEFT': '11946c1461d14016a322916157da3c7d',
 'RADAR_FRONT_RIGHT': '491209956ee3435a9ec173dad3aaf58b',
 'RADAR_BACK_LEFT': '312aa38d0e3e4f01b3124c523e6f9776',
 'RADAR_BACK_RIGHT': '07b30d5eb6104e79be58eadf94382bc1',
 'LIDAR_TOP': '9d9bf11fb0e144c8b446d54a8a00184f',
 'CAM_FRONT': 'e3d495d4ac534d54b321f50006683844',
 'CAM_FRONT_RIGHT': 'aac7867ebf4f446395d29fbd60b63b3b',
 'CAM_BACK_RIGHT': '79dbb4460a6b40f49f9c150cb118247e',
 'CAM_BACK': '03bea5763f0f4722933508d5999c5fd8',
 'CAM_BACK_LEFT': '43893a033f9c46d4a51b5e08a67a1eb7',
 'CAM_FRONT_LEFT': 'fe5422747a7d4268a4b07fc396707b23'}
"""


img_paths = {}
camera_matrices = {}

camera_channels = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 
                    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']

for channel in camera_channels:

    cam_data_token = sample['data'][channel]
    cam_data = nusc.get('sample_data', cam_data_token)  
    # loads the sensor data of the sample / channel

#   {'token': 'e3d495d4ac534d54b321f50006683844',
#    'sample_token': 'ca9a282c9e77460f8360f564131a8af5',
#    'ego_pose_token': 'e3d495d4ac534d54b321f50006683844',
#    'calibrated_sensor_token': '1d31c729b073425e8e0202c5c6e66ee1',
#    'timestamp': 1532402927612460,
#    'fileformat': 'jpg',
#    'is_key_frame': True,
#    'height': 900,
#    'width': 1600,
#    'filename': 'samples/CAM_FRONT/n015-2018-07-24-11-22-45+0800__CAM_FRONT__1532402927612460.jpg',
#    'prev': '',
#    'next': '68e8e98cf7b0487baa139df808641db7',
#    'sensor_modality': 'camera',
#    'channel': 'CAM_FRONT'}
    
    img_paths[channel] = f"{DATASET_DIR}/{cam_data['filename']}"  

    calib_token = cam_data['calibrated_sensor_token']
    calib = nusc.get('calibrated_sensor', calib_token)

#   {'token': '1d31c729b073425e8e0202c5c6e66ee1',
#    'sensor_token': '725903f5b62f56118f4094b46a4470d8',
#    'translation': [1.70079118954, 0.0159456324149, 1.51095763913],
#    'rotation': [0.4998015430569128,
#     -0.5030316162024876,
#     0.4997798114386805,
#     -0.49737083824542755],
#    'camera_intrinsic': [[1266.417203046554, 0.0, 816.2670197447984],
#     [0.0, 1266.417203046554, 491.50706579294757],
#     [0.0, 0.0, 1.0]]
#    }

    camera_matrices[channel] = {
        'intrinsic'  : np.array(calib['camera_intrinsic']),
        'translation': np.array(calib['translation']),
        'rotation'   : Quaternion(calib['rotation']).rotation_matrix
    }

    print(f"Channel: {channel} saved.")   

    #img = Image.open(img_path)
    #plt.figure()
    #plt.title(channel)
    #plt.imshow(img)
    #plt.axis('off')
    #plt.show()


  
  

num_points = 1000 
depth_range = [5, 50]  
points_3d = np.random.uniform(low=depth_range[0], high=depth_range[1], size=(num_points, 3))


projected_points_all_cameras = {}

im_w = 1600
im_h = 900

def project_3d_2d(points_3d, im_w, im_h):

    for channel in camera_channels:
        
        front_tr  = camera_matrices[channel]["translation"]
        front_rot = camera_matrices[channel]["rotation"]
        intrinsic = camera_matrices[channel]["intrinsic"]   # 3 x 3

        R = front_rot.T
        t = (- R @ front_tr)[:, None]
        

        Rt = np.concatenate([R,t],1)   # 3 x 4 
        hpts = np.c_[points_3d, np.ones(len(points_3d))].T  # 4 x 1000
        
        c_proj =  Rt @ hpts  # 4 x 1000 

        m = c_proj[2,:] > 0
        c_proj = c_proj[:,m]
        
        print(f"we are left with {m.sum()} points in {channel}")
        
        if m.sum()>0:

            out = (intrinsic @ c_proj).T   # 1000 x 3

            out[:,0] /= out[:,-1]
            out[:,1] /= out[:,-1]
            out = out[:,:2]

            m1 = (0 <= out[:,0]) & (out[:,0] < im_w)
            m2 = (0 <= out[:,1]) & (out[:,1] < im_h)
            msk = m1 & m2   
            
            out = out[msk]
                        
            print(f"For {channel}, we got {len(out)} pictures")
            
            if len(out) > 0:
                projected_points_all_cameras[channel] = out
        

project_3d_2d(points_3d, im_w, im_h)


