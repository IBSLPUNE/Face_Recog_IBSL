import frappe
import json
import face_recognition
import numpy as np

@frappe.whitelist(allow_guest=True)
def save_face_embedding(employee_id, image_base64, action=None):
    """
    Enroll, check-in, or check-out employee face.
    - employee_id: ID of the Employee (string)
    - image_base64: base64 encoded image from frontend
    - action: "enroll", "checkin", or "checkout"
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

        # Get employee record
        emp = frappe.get_doc("Employee", employee_id)

        if action == "enroll":
            emp.custom_face_embedding = json.dumps(embedding)
            emp.save(ignore_permissions=True)
            frappe.db.commit()
            return {"status": "success", "message": f"✅ Enrollment completed for {employee_id}"}

        elif action in ["checkin", "checkout"]:
            if not emp.custom_face_embedding:
                frappe.throw("Employee not enrolled. Please enroll first.")

            stored_embedding = np.array(json.loads(emp.custom_face_embedding))
            distance = np.linalg.norm(np.array(embedding) - stored_embedding)

            if distance > 0.6:
                frappe.throw("Face does not match enrolled employee.")

            log_type = "IN" if action == "checkin" else "OUT"

            frappe.get_doc({
                "doctype": "Employee Checkin",
                "employee": employee_id,
                "log_type": log_type
            }).insert(ignore_permissions=True)
            frappe.db.commit()

            if action == "checkin":
                today = frappe.utils.today()
                attendance = frappe.get_all("Attendance", filters={"employee": employee_id, "attendance_date": today})
                if not attendance:
                    att = frappe.get_doc({
                        "doctype": "Attendance",
                        "employee": employee_id,
                        "attendance_date": today,
                        "status": "Present"
                    })
                    att.insert(ignore_permissions=True)
                    frappe.db.commit()

                return {"status": "success", "message": f"✅ Employee {employee_id} checked in successfully. Attendance marked."}

            elif action == "checkout":
                return {"status": "success", "message": f"✅ Employee {employee_id} checked out successfully."}

        else:
            frappe.throw("Invalid action. Use 'enroll', 'checkin', or 'checkout'.")

    except Exception as e:
        frappe.log_error(frappe.get_traceback(), "Face Checkin Error")
        return {"status": "error", "message": str(e)}

