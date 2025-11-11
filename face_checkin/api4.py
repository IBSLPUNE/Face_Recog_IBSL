import frappe
import json
import face_recognition
import numpy as np

@frappe.whitelist(allow_guest=True)
def save_face_embedding(employee_id, image_base64):
    """
    Enroll employee face.
    - employee_id: ID of the Employee (string)
    - image_base64: base64 encoded image from frontend
    """
    frappe.flags.allow_guest = True
    frappe.flags.ignore_csrf = True

    import base64
    from io import BytesIO
    from PIL import Image

    try:
        if not employee_id:
            frappe.throw("Employee ID is required")
        if not image_base64:
            frappe.throw("No image received")

        # Decode image
        image_data = base64.b64decode(image_base64.split(",")[-1])
        img = Image.open(BytesIO(image_data)).convert("RGB")
        img_np = np.array(img)

        # Extract face embedding
        encodings = face_recognition.face_encodings(img_np)
        if not encodings:
            frappe.throw("No face found in image")

        embedding = encodings[0].tolist()

        # Save embedding in Employee
        emp = frappe.get_doc("Employee", employee_id)
        emp.custom_face_embedding = json.dumps(embedding)
        emp.save(ignore_permissions=True)
        frappe.db.commit()

        return {"status": "success", "message": f"✅ Enrollment completed for {employee_id}"}

    except Exception as e:
        frappe.log_error(frappe.get_traceback(), "Face Enrollment Error")
        return {"status": "error", "message": str(e)}
