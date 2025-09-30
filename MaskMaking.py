import nibabel as nib
import os
import numpy as np

data_dir = 'S:/GVuilleumier/GVuilleumier/groups/jies/Spatial_Navigation/Final_data/Atlas/ROIs'
# Load the HCP atlas image
atlas_img = nib.load(os.path.join(data_dir, 'HCP-MMP_1mm.nii.gz'))
# # Load the CSV file with region information
import csv
region_data = []
with open(os.path.join(data_dir, 'HCP-MMP1_UniqueRegionList.csv'), 'r') as csvfile:
    reader = csv.DictReader(csvfile, delimiter=',')  # Use comma as the delimiter
    for row in reader:
        region_data.append(row)
# Define the region labels you want to extract
regions_to_extract = ['4_L', '4_R'] 
# Create masks for the specified regions
for region_label in regions_to_extract:
    for row in region_data:
        if row.get('RegionName', '').lower() == region_label.lower():
            region_id = int(row['regionID'])
            mask = (atlas_img.get_fdata() == region_id).astype(int)
            # Ensure the mask is binary
            mask[mask > 0] = 1
            mask_img = nib.Nifti1Image(mask, atlas_img.affine)
            mask_filename = f'{region_label}_mask.nii.gz'
            mask_filepath = os.path.join(data_dir, mask_filename)
            nib.save(mask_img, mask_filepath)
            print(f"Created {mask_filepath}")
print("Extraction complete.")

### Merge masks
## List of mask filenames you want to merge
# masks_to_merge = ['102.L.7Am.nii.gz', '282.R.7Am.nii.gz',
# '101.L.7AL.nii.gz', '281.R.7AL.nii.gz',
# '105.L.7Pm.nii.gz', '285.R.7Pm.nii.gz',
# '108.L.LIPv.nii.gz', '288.R.LIPv.nii.gz',
# '110.L.VIP.nii.gz', '290.R.VIP.nii.gz',
# '107.L.LIPd.nii.gz', '287.R.LIPd.nii.gz',
# '106.L.AIP.nii.gz', '286.R.AIP.nii.gz',
# ]
masks_to_merge = ['4_L_mask.nii.gz', '4_R_mask.nii.gz']
# Initialize an empty merged mask with zeros
merged_mask = np.zeros_like(nib.load(os.path.join(data_dir, masks_to_merge[0])).get_fdata(), dtype=np.uint8)
# Load and merge the individual masks
for mask_filename in masks_to_merge:
    mask_img = nib.load(os.path.join(data_dir, mask_filename))
    mask_data = mask_img.get_fdata()
    merged_mask = np.logical_or(merged_mask, mask_data).astype(np.uint8)
# Create a NIfTI image for the merged mask
merged_mask_img = nib.Nifti1Image(merged_mask, mask_img.affine)
# Save the merged mask as a NIfTI file
merged_mask_filename = 'M1_mask.nii.gz'
merged_mask_filepath = os.path.join(data_dir, merged_mask_filename)
nib.save(merged_mask_img, merged_mask_filepath)
print(f"Created {merged_mask_filepath}")

# # ### Create a whole-brain mask
# # data_dir = 'C:/Jie_Documents/Navigation/Script/RSA/Atlas'
# # # Load the HCP atlas image
# # atlas_img = nib.load(os.path.join(data_dir, 'HCP-MMP_1mm.nii.gz'))
# # # Create a whole-brain mask
# # whole_brain_mask = (atlas_img.get_fdata() > 0).astype(int)  # Assuming nonzero values represent brain regions
# # whole_brain_mask_img = nib.Nifti1Image(whole_brain_mask, atlas_img.affine)
# # # Save the whole-brain mask as a NIfTI file
# # whole_brain_mask_filename = 'whole_brain_mask.nii.gz'
# # whole_brain_mask_filepath = os.path.join(data_dir, whole_brain_mask_filename)
# # nib.save(whole_brain_mask_img, whole_brain_mask_filepath)
# # print(f"Created {whole_brain_mask_filepath}")



# ## subcortical regions

# data_dir = 'S:/GVuilleumier/GVuilleumier/groups/jies/Spatial_Navigation/Final_data/Atlas/ROIs/HCPex_v1.1'
# # Load the HCP atlas image
# atlas_img = nib.load(os.path.join(data_dir, 'HCPex.nii.gz'))
# # Load the CSV file with region information
# import csv
# region_data = []
# with open(os.path.join(data_dir, 'HCPex_list.csv'), 'r') as csvfile:
#     reader = csv.DictReader(csvfile, delimiter=',')  # Use comma as the delimiter
#     for row in reader:
#         region_data.append(row)
# # Define the region labels you want to extract
# regions_to_extract = ['L_Caud', 'R_Caud'] 
# # Create masks for the specified regions
# for region_label in regions_to_extract:
#     for row in region_data:
#         if row.get('RegionName', '').lower() == region_label.lower():
#             region_id = int(row['regionID'])
#             mask = (atlas_img.get_fdata() == region_id).astype(int)
#             # Ensure the mask is binary
#             mask[mask > 0] = 1
#             mask_img = nib.Nifti1Image(mask, atlas_img.affine)
#             mask_filename = f'{region_label}_mask.nii.gz'
#             mask_filepath = os.path.join(data_dir, mask_filename)
#             nib.save(mask_img, mask_filepath)
#             print(f"Created {mask_filepath}")
# print("Extraction complete.")