from flask import Flask, request, render_template, jsonify, send_from_directory,render_template
import os
import numpy as np
import nibabel as nib
from datetime import datetime

app = Flask(__name__)

# ensure uploads folder exists
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    patient_name = request.form.get('patientName')
    patient_id = request.form.get('patientId')
    dob = request.form.get('dob')

    image_file = request.files.get('image')
    mask_file = request.files.get('mask')

    if not (patient_name and patient_id and dob and image_file and mask_file):
        return jsonify({'error': 'Missing fields or files'}), 400

    # create patient-specific folder
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    patient_folder = os.path.join(UPLOAD_FOLDER, f"{patient_name}_{patient_id}_{timestamp}")
    os.makedirs(patient_folder, exist_ok=True)

    # save uploaded npy files
    image_npy_path = os.path.join(patient_folder, 'image.npy')
    mask_npy_path = os.path.join(patient_folder, 'mask.npy')
    image_file.save(image_npy_path)
    mask_file.save(mask_npy_path)

    # convert npy to nii
    image_arr = np.load(image_npy_path)
    mask_arr = np.load(mask_npy_path)

    # cast to safe dtypes for NIfTI
    image_arr = image_arr.astype(np.float32)
    mask_arr = mask_arr.astype(np.uint8)

    image_nii_path = os.path.join(patient_folder, 'image.nii.gz')
    mask_nii_path = os.path.join(patient_folder, 'mask.nii.gz')

    nib.save(nib.Nifti1Image(image_arr, affine=np.eye(4)), image_nii_path)
    nib.save(nib.Nifti1Image(mask_arr, affine=np.eye(4)), mask_nii_path)

    # return URLs for Niivue (these point to the /files route above)
    rel_image_path = os.path.relpath(image_nii_path, UPLOAD_FOLDER)
    rel_mask_path = os.path.relpath(mask_nii_path, UPLOAD_FOLDER)
    image_url = f"/files/{rel_image_path}"
    mask_url = f"/files/{rel_mask_path}"

    return jsonify({
        'message': 'Files uploaded and converted successfully.',
        'image_url': image_url,
        'mask_url': mask_url
    })

@app.route('/files/<path:filename>')
def serve_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=True)
