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

DATASET_DIR = "../data-v1/"  # Update with your dataset directory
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

    # points_3d is not 3 x N
    
    for channel in camera_channels:
        
        front_tr  = camera_matrices[channel]["translation"]
        front_rot = camera_matrices[channel]["rotation"]
        intrinsic = camera_matrices[channel]["intrinsic"]   # 3 x 3

        R = front_rot.T
        t = (- R @ front_tr)[:, None]
        

        Rt = np.concatenate([R,t],1)   # 3 x 4 
        hpts = np.concatenate([points_3d, np.ones(points_3d.shape[1])[None, :]])   # 4 x N
        
        c_proj =  Rt @ hpts  # 3 x N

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
        


### real nuScenes data:


from nuscenes.utils.data_classes import LidarPointCloud

lidar_data = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
lidar_path= lidar_data["filename"]



print(lidar_path)

pc = LidarPointCloud.from_file(DATASET_DIR+lidar_path)

# pc.points   # 4 x 34688

points_3d = pc.points[:3]   # 3 x N

"""
In [23]: points_3d.max(0)
Out[23]: array([96.852745, 98.59201 , 19.028015], dtype=float32)

In [24]: points_3d.min(0)
Out[24]: array([-57.995846 , -96.290405 ,  -3.4167116], dtype=float32)
"""


lidar_calib_data  = nusc.get("calibrated_sensor", lidar_data["calibrated_sensor_token"]) 

"""
{'token': 'a183049901c24361a6b0b11b8013137c',
 'sensor_token': 'dc8b396651c05aedbb9cdaae573bb567',
 'translation': [0.943713, 0.0, 1.84023],
 'rotation': [0.7077955119163518,
  -0.006492242056004365,
  0.010646214713995808,
  -0.7063073142877817],
 'camera_intrinsic': []}
"""

lidar_R = Quaternion(lidar_calib_data["rotation"]).rotation_matrix
lidar_t = np.array(lidar_calib_data["translation"])[:,None]


"""
In [29]: lidar_R
Out[29]: 
array([[ 0.00203327, -0.99998053, -0.00589965],
       [ 0.99970406,  0.00217566, -0.02422936],
       [ 0.02424172, -0.00584864,  0.99968902]])


so technically if i stand on the IMU frame:

my x-axis should point to the Lidar's y-axis
my y-axis should point opposite ways to the lidar x-axis 
and z-axis should be the same

"""

# lte as lidar to ego


Rt = np.concatenate([lidar_R,lidar_t],1)   # 3 x 4 

real_points = np.concatenate([points_3d, np.ones(points_3d.shape[1])[None,:]], 0)

ego_points = Rt @ real_points    # 3 x N


project_3d_2d(ego_points, im_w, im_h)