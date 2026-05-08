import numpy as np
import cv2
import xml.etree.ElementTree as ET
import pydicom
import os
import SimpleITK as sitk

xml_folder_path = "AllXML"
dicom_folder_path = "AllDICOMs"
nrrd_folder_path = "AllNRRD"

os.makedirs(nrrd_folder_path, exist_ok=True)

for xml_file in os.listdir(xml_folder_path):
    if xml_file.endswith('.xml'):
        base = xml_file[:-4]  # remove .xml
        dicom_candidates = [f for f in os.listdir(dicom_folder_path) if f.startswith(base + '_') and f.endswith('.dcm')]
        if dicom_candidates:
            dicom_path = os.path.join(dicom_folder_path, dicom_candidates[0])
            ds = pydicom.dcmread(dicom_path)
            img = ds.pixel_array
            mask = np.zeros_like(img, dtype=np.uint8)
            xml_path = os.path.join(xml_folder_path, xml_file)
            tree = ET.parse(xml_path)
            root = tree.getroot()
            for roi in root.iter('dict'):
                name = None
                points = []
                for i, elem in enumerate(list(roi)):
                    if elem.text == "Name":
                        name = list(roi)[i+1].text
                    if elem.text == "Point_px":
                        pt_array = list(roi)[i+1]
                        for p in pt_array:
                            xy = p.text.strip("()").split(",")
                            x, y = int(float(xy[0])), int(float(xy[1]))
                            points.append([x, y])
                if name == "Calcification":
                    if len(points) > 1:
                        pts = np.array(points, dtype=np.int32)
                        cv2.fillPoly(mask, [pts], 255)
                    else:
                        x, y = points[0]
                        cv2.circle(mask, (x, y), 3, 255, -1)
            nrrd_path = os.path.join(nrrd_folder_path, base + ".nrrd")
            sitk.WriteImage(sitk.GetImageFromArray(mask), nrrd_path)