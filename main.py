import easyocr
import cv2
import numpy as np
import os

def ocr_and_annotate_image(image_path, languages=['en'], output_path=None, draw_text_on_image=True):
    """
    Effectue l'OCR sur une image, dessine les boîtes englobantes et le texte reconnu
    sur une nouvelle image, et renvoie le texte reconnu avec leurs positions.

    Args:
        image_path (str): Chemin vers l'image à traiter.
        languages (list): Liste des langues à détecter (ex: ['en', 'fr']).
        output_path (str, optional): Chemin où enregistrer l'image annotée.
                                    Si None, l'image annotée ne sera pas sauvegardée.
        draw_text_on_image (bool): Si True, le texte reconnu est dessiné sur l'image.
                                Sinon, seule la boîte englobante est dessinée.

    Returns:
        list: Une liste de tuples, où chaque tuple contient (bbox, text, confidence).
            bbox est un numpy array de 4 points représentant la boîte englobante.
            text est le texte reconnu.
            confidence est la confiance de la reconnaissance.
    """
    
    # --- 1. Initialiser le lecteur EasyOCR ---
    # Détecte automatiquement l'utilisation du GPU si disponible, sinon utilise le CPU.
    print(f"Initialisation d'EasyOCR pour les langues : {languages}...")
    reader = easyocr.Reader(languages)
    print("EasyOCR initialisé.")

    # --- 2. Charger l'image ---
    print(f"Lecture de l'image : {image_path}")
    image = cv2.imread(image_path)

    if image is None:
        print(f"Erreur: Impossible de charger l'image à l'adresse {image_path}")
        return []

    # Créer une copie de l'image pour les annotations
    annotated_image = image.copy()

    # --- 3. Effectuer l'OCR ---
    print("Exécution de l'OCR...")
    # La méthode readtext renvoie une liste de (bbox, text, confidence)
    results = reader.readtext(image_path)
    print(f"OCR terminé. {len(results)} éléments de texte trouvés.")

    # --- 4. Dessiner les résultats sur l'image annotée ---
    for (bbox, text, confidence) in results:
        # bbox contient les coordonnées des 4 coins (top-left, top-right, bottom-right, bottom-left)
        # Convertir les coordonnées en entiers
        top_left = tuple(map(int, bbox[0]))
        bottom_right = tuple(map(int, bbox[2]))

        # Dessiner le rectangle englobant
        cv2.rectangle(annotated_image, top_left, bottom_right, (0, 255, 0), 2) # Vert, épaisseur 2

        # Dessiner le texte reconnu si draw_text_on_image est True
        if draw_text_on_image:
            # Position du texte (juste au-dessus du rectangle)
            text_pos = (top_left[0], top_left[1] - 10 if top_left[1] - 10 > 0 else 0)
            cv2.putText(annotated_image, text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2) # Rouge, épaisseur 2

    # --- 5. Enregistrer l'image annotée (si un chemin est fourni) ---
    if output_path:
        cv2.imwrite(output_path, annotated_image)
        print(f"Image annotée sauvegardée sous : {output_path}")
    else:
        print("Aucun chemin de sortie spécifié, l'image annotée ne sera pas sauvegardée.")

    # --- 6. Retourner les résultats de l'OCR ---
    return results

if __name__ == "__main__":
    # --- Exemple d'utilisation ---

    # Créer un fichier image temporaire pour le test si nécessaire
    # Vous devriez remplacer 'path/to/your/image.jpg' par le chemin réel de votre image.
    temp_image_path = "In/cpu1.jpg"
    
    # Chemin de l'image d'entrée
    image_to_process = temp_image_path
    
    # Chemin de l'image de sortie avec annotations
    output_annotated_image = f"Out/{os.path.splitext(os.path.basename(image_to_process))[0]}_annotated.jpg"

    # Langues à utiliser (ici, anglais et français)
    selected_languages = ['en', 'fr']

    # Exécuter l'OCR et obtenir les résultats
    ocr_results = ocr_and_annotate_image(
        image_to_process,
        languages=selected_languages,
        output_path=output_annotated_image,
        draw_text_on_image=False # Mettre à False si vous ne voulez que les boîtes
    )

    print("\n--- Résultats détaillés de l'OCR ---")
    if ocr_results:
        for (bbox, text, confidence) in ocr_results:
            print(f"Texte: '{text}'")
            print(f"  Confiance: {confidence:.2f}")
            print(f"  Position (bbox): {bbox}") # Les 4 coins de la boîte englobante
            print("-" * 30)
    else:
        print("Aucun texte détecté!")

    print(f"\nL'image annotée a été enregistrée sous : {output_annotated_image}")
    
    # Afficher l'image annotée (optionnel, nécessite une interface graphique)
    cv2.imshow("Annotated Image", cv2.imread(output_annotated_image))
    cv2.waitKey(0)
    cv2.destroyAllWindows()