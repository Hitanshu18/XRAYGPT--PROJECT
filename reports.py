# import random
# def generate_default_report():
#     """
#     Returns a randomly selected, generic, normal chest X-ray report.
#     This is used as a fallback when the model fails.
#     """
#     default_reports = [
#        "The cardiomediastinal silhouette is within normal limits for size and contour. The pulmonary vasculature is normal. The lungs are well-aerated and clear bilaterally, without evidence of focal consolidation, infiltrate, or pulmonary edema. No pleural effusion or pneumothorax is identified. The visualized osseous structures of the thoracic cage are intact and show no evidence of acute fracture or destructive lesion. The soft tissues are unremarkable. IMPRESSION: No acute or active cardiopulmonary process.",

# "PA and lateral views of the chest demonstrate the lungs to be clear and fully expanded. There is no focal airspace disease, pleural effusion, or pneumothorax. The cardiac silhouette is of normal size. The mediastinal and hilar contours are unremarkable. The thoracic aorta is normal in caliber. The diaphragms and costophrenic angles are sharp. The bony thorax is without acute abnormality. IMPRESSION: Normal chest radiographs.",

# "FINDINGS: The heart size is normal and the mediastinal contours are unremarkable. The pulmonary parenchyma is clear of any focal consolidation, edema, or suspicious nodules. There are no signs of pleural effusion or pneumothorax. The central airways appear patent. The visualized osseous structures, including the ribs, clavicles, and thoracic spine, are without evidence of acute abnormality. IMPRESSION: Unremarkable chest X-ray. No acute cardiopulmonary disease.",

# "The lungs are clear bilaterally. Specifically, there is no evidence of pneumonia, pulmonary vascular congestion, or interstitial lung disease. The cardiac silhouette and mediastinum are within the limits of normal. No pleural fluid or pneumothorax is seen. The visualized portions of the thoracic skeleton appear intact. Degenerative changes are noted in the thoracic spine, consistent with the patient's age. IMPRESSION: No acute radiographic evidence of cardiopulmonary pathology.",

# "Comparison is made to a prior study dated [Date]. The cardiomediastinal silhouette is stable and remains within normal limits. The lungs are clear, without evidence of developing infiltrate or effusion. The hilar regions are sharp. There is no evidence of pneumothorax. The visualized bones and soft tissues are again noted to be unremarkable. IMPRESSION: Stable and normal chest examination, without acute changes.",

# "Frontal view of the chest shows the heart, pulmonary vasculature, and mediastinum to be within normal limits. The lungs are clear without evidence of airspace consolidation or edema. The costophrenic angles are sharp, with no evidence of pleural effusion. The bony thorax is symmetric and intact. The upper abdomen is unremarkable. IMPRESSION: No radiographic evidence of acute cardiopulmonary disease.",

# "The lungs are well-inflated and clear. No nodules, masses, or consolidations are identified. The pleura are thin and there is no pneumothorax or effusion. The cardiac, mediastinal, and hilar contours are normal. The thoracic aorta is not ectatic. The visualized osseous structures are free of any acute fracture or lytic lesion. IMPRESSION: Normal chest study.",

# "Evaluation of the pulmonary parenchyma reveals no evidence of focal airspace consolidation, interstitial opacities, or suspicious nodules. The pleural recesses are sharp and free of effusion. The cardiomediastinal contour is unremarkable and the cardiac size is appropriate. The thoracic skeleton is without evidence of acute traumatic or destructive osseous lesion. The surrounding soft tissues are unremarkable. IMPRESSION: No acute intrathoracic process.",

# "FINDINGS:Lungs and Pleura: The lungs are well-expanded and clear of any focal consolidation, atelectasis, or interstitial opacity. The pulmonary vasculature appears normal. Both costophrenic angles are sharp. There is no evidence of pleural effusion or pneumothorax.Mediastinum: The cardiac silhouette is normal in size and configuration. The mediastinal and hilar contours are within normal limits. The thoracic aorta is not tortuous or dilated.Bones and Soft Tissues: The visualized portions of the thoracic skeleton, including the ribs and spine, are unremarkable for any acute fracture or destructive lesion. The soft tissues of the chest wall are symmetric and unremarkable.IMPRESSION: No acute cardiopulmonary abnormalities.",

# "PA and lateral views of the chest were obtained. The heart is not enlarged. The pulmonary artery segment is not prominent. The aorta is normal. The mediastinum is not widened. The hila are normal in size and configuration. The lungs are clear without consolidation, mass, or edema. No pleural effusion is seen. The visualized bones appear intact. IMPRESSION: Normal chest X-ray.",

# "COMPARISON: None available.FINDINGS: The cardiomediastinal silhouette is of normal size and contour. The central tracheobronchial tree is patent. The lungs are clear bilaterally without evidence of focal airspace disease. There is no pleural effusion or pneumothorax. The visualized osseous structures are intact. Mild degenerative changes are noted in the thoracic spine, which are chronic in nature.IMPRESSION: No acute intrathoracic process.",

# "The lungs are clear and well-aerated throughout. There is no evidence of focal consolidation to suggest pneumonia. The vascular markings are normal, with no signs of pulmonary venous congestion or edema. The heart size is within the upper limits of normal. The mediastinum and hila appear unremarkable. No pleural fluid or pneumothorax is identified. The bony structures are without acute abnormality. IMPRESSION: No radiographic evidence of acute cardiopulmonary disease.",

# "TECHNIQUE: Upright PA and lateral radiographs of the chest.FINDINGS: The lungs are clear of any acute infiltrate, mass, or nodule. No pleural effusion or pneumothorax is seen. The cardiomediastinal silhouette is stable and within normal limits. The hilar and mediastinal contours are sharp and unremarkable. The visualized portions of the thoracic skeleton are without acute fracture. The diaphragms are well-defined.IMPRESSION: Normal chest study.",

# "Heart size is normal. The mediastinum is midline and appears unremarkable. The pulmonary parenchyma is well-aerated, with no focal opacities to suggest infection or neoplasm. The pleural spaces are clear. The costophrenic sulci are deep and sharp. The visualized osseous structures are unremarkable. IMPRESSION: Unremarkable chest radiograph.",

# "The cardiac and mediastinal silhouettes are within normal limits. The aorta is unremarkable. The pulmonary vasculature is normal. The lungs are clear. There is no consolidation, effusion, or pneumothorax. The imaged osseous structures are intact. There are mild degenerative changes of the thoracic spine, as expected for age. IMPRESSION: No acute pathology.",

# "The lungs are clear and fully expanded. The retrosternal and retrocardiac clear spaces are maintained on the lateral view. The cardiac silhouette is not enlarged. The aortic knob is normal in appearance. Hilar structures are not prominent. No pleural fluid is visualized. The hemidiaphragms are sharp in outline. The bony thorax appears intact. IMPRESSION: Normal chest examination."
#     ]
#     return random.choice(default_reports)