import cv2
import numpy as np
import pytesseract
import sys

def empty(a):
    pass

def order_points(pts):
    """
    Sākuma koordinātes sakārto fiksētā secībā:
    1. Augša-kreisi, 2. Augša-labi, 3. Apakša-labi, 4. Apakša-kreisi.
    """
    rect = np.zeros((4, 2), dtype="float32")

    # Augšējam kreisajam punktam būs mazākā summu vērtība (x+y)
    # Apakšējam labajam punktam būs lielākā summu vērtība
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # now, compute the difference between the points, the
    # top-right point will have the smallest difference, whereas
    # the bottom-left will have the largest difference
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    # return the ordered coordinates
    return rect

def four_point_transform(image, pts):
    """
    Veic ģeometrisko transformāciju, lai iztaisnotu atrasto dokumentu.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # Aprēķinām jaunā attēla platumu (maksimālais attālums pa X asi)
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    # Definējam augstumu, izmantojot ISO A4 lapas proporciju (1:1.414)
    maxHeight = int(maxWidth * 1.4142)

    # Definējam mērķa punktus "skatam no augšas" (Top-down view)
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    # Aprēķinām perspektīvas transformācijas matricu un pielietojam to
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    # return the warped image
    return warped

def deskew(image):
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply binary inverse threshold to highlight text lines
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Find line segments
    lines = cv2.HoughLinesP(thresh, 1, np.pi / 180, threshold=100, minLineLength=50, maxLineGap=10)

    if lines is None:
        return image

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.arctan2(y2 - y1, x2 - x1) * 180.0 / np.pi
        if -15 < angle < 15:  # Filter for horizontal-ish lines
            angles.append(angle)

    if not angles:
        return image

    median_angle = np.median(angles)

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), borderValue=(255, 255, 255))

    return rotated

def main():
    # 1. Tesseract OCR konfigurācija
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    print("Sistēma inicializēta. Tesseract ir savienots!")

    # 2. Attēla ielāde un pārbaude
    image_path = "test_bilde_1.jpg"
    orig = cv2.imread(image_path)
    
    if orig is None:
        print(f"KĻŪDA: Neizdevās ielādēt attēlu '{image_path}'. Pārbaudi faila nosaukumu!")
        sys.exit()

    image = orig.copy()

    # Saglabājam proporciju starp oriģinālu un apstrādes attēlu
    ratio = orig.shape[0] / 800.0

    # Samazinām attēlu ātrākai apstrādei
    height = 800
    width = int(image.shape[1] * height / image.shape[0])
    original_resized = cv2.resize(image, (width, height))

    # 3. ALGORITMS 1: Attēla sagatavošana un malu noteikšana (Canny Edge Detection)
    gray = cv2.cvtColor(original_resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Canny Setup phase
    cv2.namedWindow("Canny Setup")
    cv2.createTrackbar("Slieksnis", "Canny Setup", 97, 255, empty)

    print("\n--- SAGATAVOŠANA ---")
    print("Noregulē Canny slaideri un nospied ENTER vai 'c', lai turpinātu...")

    final_dilated_image = None

    while True:
        slieksnis_val = cv2.getTrackbarPos("Slieksnis", "Canny Setup")

        edged = cv2.Canny(blurred, slieksnis_val, 255)
        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(edged, kernel, iterations=1)

        display_img = original_resized.copy()
        cv2.putText(display_img, '1. Adjust threshold until', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(display_img, '   page edges are continuous', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(display_img, '2. Press ENTER when clear', (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Originals ar konturu", display_img)
        cv2.imshow("Malu noteiksana (Canny)", dilated)

        key = cv2.waitKey(1) & 0xFF
        if key == 13 or key == ord("c"):
            final_dilated_image = dilated
            cv2.destroyWindow("Canny Setup")
            cv2.destroyWindow("Malu noteiksana (Canny)")
            break
    
    print("\n[INFO] Canny iestatījumi fiksēti. Sākta dokumenta apstrāde...")

    # 4. ALGORITMS 2: Kontūru atrašana un ģeometriskā proksimācija
    contours, _ = cv2.findContours(final_dilated_image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    print(f"Pārbauda {len(contours)} atrastās kontūras...")

    # Kārtojam kontūras pēc laukuma (dilstoši) un paņemam 5 lielākās
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    doc_contour = None

    for i, contour in enumerate(contours):
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

        # Ja proksimētajai kontūrai ir tieši 4 punkti, pieņemam, ka tas ir dokuments
        if len(approx) == 4:
            doc_contour = approx
            print(f"Dokumenta kontūra (4 punkti) atrasta ar {i+1}. mēģinājumu.")
            break

    if doc_contour is None:
        print("BRĪDINĀJUMS: Dokumenta 4 punktu kontūra netika atrasta!")
    else:
        # Uzzīmējam zaļo rāmi uz samazinātā attēla apskatei
        cv2.drawContours(original_resized, [doc_contour], -1, (0, 255, 0), 3)
        cv2.imshow("Originals ar konturu", original_resized)

        # Mērogojam punktus atpakaļ uz lielās (oriģinālās) izšķirtspējas koordinātēm
        pts = doc_contour.reshape(4, 2) * ratio

        # 5. ALGORITMS 3: Perspektīvas labošana (Perspective Transform)
        warped_high_res = four_point_transform(orig, pts)

        # 7. ALGORITMS 5: Teksta sagāzuma labošana (Deskewing)
        warped_high_res = deskew(warped_high_res)

        # Samazinām iztaisnoto attēlu apskatei
        warped_display_width = int(warped_high_res.shape[1] * 800 / warped_high_res.shape[0])
        warped_display = cv2.resize(warped_high_res, (warped_display_width, 800))

        # 6. ALGORITMS 4: Attēla tīrīšana un teksta atpazīšana (OCR)
        gray_warped = cv2.cvtColor(warped_high_res, cv2.COLOR_BGR2GRAY)
        
        # Adaptīvā sliekšņošana (Adaptive Thresholding) teksta izcelšanai
        cleaned_doc = cv2.adaptiveThreshold(
            gray_warped, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
        )

        # Izvelkam tekstu, izmantojot Tesseract (norādot latviešu valodu)
        extracted_text = pytesseract.image_to_string(cleaned_doc, lang='lav')

        # Saglabājam rezultātu .txt failā (obligāti UTF-8, lai saglabātu garumzīmes)
        output_filename = 'skenetais_teksts.txt'
        with open(output_filename, 'w', encoding='utf-8') as f:
            f.write(extracted_text)
        print(f"\n[VEIKSME] Teksts veiksmīgi saglabāts failā: {output_filename}")
        print("\n--- NOLASĪTAIS TEKSTS ---\n")
        print(extracted_text)

        # Sagatavojam tīro attēlu apskatei
        cleaned_doc_display_width = int(cleaned_doc.shape[1] * 800 / cleaned_doc.shape[0])
        cleaned_doc_display = cv2.resize(cleaned_doc, (cleaned_doc_display_width, 800))

        # Parādām beigu rezultāta logus
        cv2.imshow("Iztaisnotais Dokuments", warped_display)
        cv2.imshow("Sagatavots OCR lasisanai", cleaned_doc_display)

    # Parādām tehniskos logus
    # cv2.imshow("Originals ar konturu", original_resized)
    # cv2.imshow("Malu noteiksana (Canny)", edged)

    # Gaidām lietotāja rīcību: lai izietu, jānospiež 'q'
    print("\nNospied 'q' pogu, atrodoties uz jebkura attēla loga, lai aizvērtu programmu.")
    while True:
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
            
    cv2.destroyAllWindows()

# Šī rinda nodrošina, ka kods tiek izpildīts tikai tad, ja tas tiek palaists tieši
if __name__ == "__main__":
    main()