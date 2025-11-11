import frappe
import json
import face_recognition
import numpy as np
from io import BytesIO
from PIL import Image
import os

@frappe.whitelist(allow_guest=True)
def generate_face_embedding_from_employee_photo(employee_id):
    """
    Generate face embedding from Employee's 'image' field and save it to 'custom_face_embedding'.
    Supports PNG, JPG, etc.
    """
    try:
        if not employee_id:
            frappe.throw("Employee ID is required")

        emp = frappe.get_doc("Employee", employee_id)

        if not emp.image:
            frappe.throw("Employee photo not found. Please upload a photo in 'image' field.")

        file_name = emp.image  # Attach/Image field value

        # Get the File doc
        file_doc = None
        try:
            file_doc = frappe.get_doc("File", {"file_name": file_name})
        except frappe.DoesNotExistError:
            # fallback: get first attached file
            file_list = frappe.get_all(
                "File",
                filters={"attached_to_doctype": "Employee", "attached_to_name": employee_id},
                fields=["name", "file_name", "is_private"]
            )
            if file_list:
                file_doc = frappe.get_doc("File", file_list[0].name)

        if not file_doc:
            frappe.throw("Cannot find the uploaded file in ERPNext. Try re-uploading.")

        # Determine file path
        if file_doc.is_private:
            file_path = frappe.get_site_path("private", "files", file_doc.file_name)
        else:
            file_path = frappe.get_site_path("public", "files", file_doc.file_name)

        if not os.path.exists(file_path):
            frappe.throw(f"Employee image file not found at path: {file_path}")

        # Load image (works for PNG/JPG)
        with open(file_path, "rb") as f:
            img_data = f.read()

        img = Image.open(BytesIO(img_data)).convert("RGB")
        img_np = np.array(img)

        # Detect faces
        faces = face_recognition.face_locations(img_np, model="cnn")
        if not faces:
            frappe.throw("No face detected. Upload a clear frontal image.")

        encodings = face_recognition.face_encodings(img_np, known_face_locations=faces)
        if not encodings:
            frappe.throw("Failed to extract face embedding. Try a clearer image.")

        # Save embedding
        emp.custom_face_embedding = json.dumps(encodings[0].tolist())
        emp.save(ignore_permissions=True)
        frappe.db.commit()

        return {"status": "success", "message": "Face embedding generated successfully."}

    except Exception as e:
        frappe.log_error(frappe.get_traceback(), "Auto Face Embedding Error")
        return {"status": "error", "message": str(e)}

