from insightface.app import FaceAnalysis
import cv2

face_app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=-1, det_size=(320, 320))

def get_face_embedding(image_path):
    img = cv2.imread(image_path)
    faces = face_app.get(img)

    if not faces:
        return None

    return faces[0].normed_embedding.tolist()