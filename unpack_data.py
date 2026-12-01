import zipfile #going to use this because professor said to include all data preparation
import os
import random
import numpy as np

random.seed(42)
zip_path_file="Celebrity Faces Dataset.zip" #name of zip file
data_path="data/Celebrity Faces Dataset" # within this path

def extract_files(zip_path):
    with zipfile.ZipFile(zip_path_file,'r') as zip_ref:
        zip_ref.extractall("data") #extracting the data folder out

    print("success with zip file extraction ")
    return

def check_celebrities():
    names=np.array(os.listdir(data_path),dtype=str) #all items in the data folder
    is_folder=np.array([os.path.isdir(os.path.join(data_path,name)) for name in names],dtype=bool) # if item is a folder then we keep it
    is_folder&=~np.char.startswith(names,".") # skip hidden folders like .ipynb_checkpoints
    celebrities=np.sort(names[is_folder]) # easier to view all so sorted it

    print("# of celebrities: ",len(celebrities))
    print("celeb names: ", celebrities.tolist())
    return celebrities

def check_images(celebrities):
    counts=np.zeros(len(celebrities),dtype=int) # should sum to 1700 if 100 per celeb

    for idx,celebrity in enumerate(celebrities): #go through the celebrities name list
      folder_path=os.path.join(data_path,celebrity)
      files=np.array(os.listdir(folder_path),dtype=str)
      is_jpg=np.char.endswith(np.char.lower(files),".jpg") # if its a jpg file then count it
      counts[idx]=np.count_nonzero(is_jpg) #keep track of total for each celebrity name and final total below
      print(celebrity,":", counts[idx],"images")
    print("total images", counts.sum())

def split_images(celebrities):
    path_blocks=[] #each celebrity gives a (10 folds x 10 images) block of paths

    for celebrity in celebrities:
        folder_path=os.path.join(data_path,celebrity) #this shows where to find the images for the given celebrity
        files=np.array(os.listdir(folder_path),dtype=str)
        lowered=np.char.lower(files)
        is_image=np.char.endswith(lowered,".jpg") | np.char.endswith(lowered,".jpeg")
        image_filename=np.sort(files[is_image]) #sorting images
        random.shuffle(image_filename) #shuffling the images (same seed and order as before so folds are the same)
        image_paths=np.char.add(folder_path+os.sep,image_filename[:100]) #full path for each image
        path_blocks.append(image_paths.reshape(10,10)) #row k is fold k, groups of 10

    fold_paths=np.concatenate(path_blocks,axis=1) #shape (10, 170)
    fold_labels=np.tile(np.repeat(celebrities,10),(10,1)) #matching celebrity name for each path
    folds=np.stack([fold_paths,fold_labels],axis=-1) #shape (10, 170, 2): each entry is (image_path, celebrity)

    ###this is to make sure we actually have the 10 folds
    print("This is the total number of folds for testing purpose:", len(folds))
    for i in range(10):
        print("fold",i+1,":",len(folds[i]),"images")

    return folds

def validate_images(folds, celebrities):
    for i in range(10): #looping through each fold
        print("checking fold",i+1)
        labels=folds[i][:,1]
        counts=(labels[None,:]==celebrities[:,None]).sum(axis=1) #count for every celeb at once
        for celebrity,count in zip(celebrities,counts):
            if count !=10:
                print("error: ",celebrity,"has",count,"images") #in case of an issue
        print("fold",i+1,"checked")

def check_unique(folds):
    all_images=folds[:,:,0].ravel() #collecting all the image paths
    print("Total images:",all_images.size)
    print("Unique images: ", np.unique(all_images).size)


def run_extraction():
    try:
        extract_files(zip_path_file)
    except FileNotFoundError:
        print('No zip file')
    celebrities=check_celebrities()
    check_images(celebrities)
    folds=split_images(celebrities)
    validate_images(folds,celebrities)
    check_unique(folds)
    return folds