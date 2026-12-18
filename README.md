# SpeechaRT

Cette application Python propose un flux volontairement réduit de Praaline :

1. parcourir un corpus audio et ses annotations associées ;
2. visualiser la forme d’onde, le spectrogramme et les annotations d’un enregistrement ;
3. lancer Montreal Forced Aligner, Silence Detector ou CV and Syllable Segmenter depuis l’onglet **Plugins**.

Elle ne modifie pas l’application C++/Qt existante. MFA et ses modèles restent des
prérequis externes ; les données de travail MFA sont isolées dans un dossier
temporaire propre à chaque alignement. La visualisation utilise NumPy et
SoundFile ; la lecture audio utilise SoundDevice. Installez les dépendances avec
`python3 -m pip install -r requirements.txt`.

## Avant de lancer l'installation vérifier que MFA (Montreal Forced Aligner) est installé sur votre ordinateur

`mfa --version`

ou

`which mfa`        # macOS/Linux
`where mfa`        # Windows

`conda env listconda list | findstr montreal-forced-aligner`  # Windows
`conda list | grep montreal-forced-aligner`      # macOS/Linux

Si aucune de ces commandes ne renvoient à mfa, il faut l'installer.
Il faut l'installer, la version 3.x.x, pour cela voir le fichier Installationmfa_systemeexploitation.txt

Si il retrouve la mfa il faut copier le chemin avec l'étoile quand on tape :
`conda env list`

il va servir pour le plugin mfa dans SpeechaRT
/opt/anaconda3/envs/aligner/bin/mfa
Ligne à ajouter dans l'environnement Mac

## Lancer l’application

Depuis le dossier parent de `SpeechaRT`, lancez le module avec Python 3. Sous
Windows :

```powershell
python -m SpeechaRT
```

Sous macOS/Linux, utilisez `python3 -m SpeechaRT`. Si les dépendances ne sont
pas encore installées, exécutez `python -m pip install -r .\SpeechaRT\requirements.txt`
sous Windows ou `python3 -m pip install -r ./SpeechaRT/requirements.txt` sous
macOS/Linux. Le Python utilisé doit inclure Tkinter.

Pour les plugins MFA, indiquez l’exécutable `mfa` de l’environnement Conda où MFA
est installé ; vous pouvez sélectionner son chemin complet dans l’application.

Pour l’alignement MFA, la transcription peut être un fichier texte (`.txt` ou
`.lab`) ou un fichier Transcriber (`.trs`) ; dans ce dernier cas, le texte des
tours est transmis à MFA. Le premier onglet **Corpus** permet de
charger un dossier (recherche récursive des fichiers audio) ou d’ajouter des
audios individuellement, puis de retirer des entrées. Les fichiers TextGrid et
TRS ayant le même nom de base et se trouvant à côté d’un audio sont associés
automatiquement et affichés dans deux colonnes distinctes. Si les deux existent,
**Ouvrir la sélection** charge le TextGrid. Sélectionnez une entrée et choisissez
**Ouvrir la sélection**
(ou double-cliquez) pour passer à l’onglet **Visualisation** avec son audio et
ses annotations. La commande **Correction…** permet d’indiquer si la correction
est terminée et par qui ; ces informations sont conservées dans le fichier
`.praaline-corpus.json` du dossier du corpus. Les fichiers Transcriber `.trs` peuvent aussi être ouverts
séparément depuis le menu **Fichier** ; leurs tours et points de synchronisation
sont affichés sous forme d’intervalles dans un tier par locuteur.

Dans **Visualisation**, le bouton **Vidéo** affiche un panneau latéral. Choisissez
**Ouvrir une vidéo…** pour l’associer manuellement à l’audio courant ; cette
association est mémorisée pour les prochaines ouvertures. La vidéo suit la
position et la lecture de l’audio, et peut aussi être lue ou déplacée séparément
lorsque l’audio est arrêté. Les boutons **Image précédente** et **Image
suivante** permettent de naviguer une frame à la fois lorsque l’audio est
arrêté ; le curseur rouge du signal suit alors la position vidéo et le numéro
de l’image s’affiche en haut à droite de l’aperçu. Le compteur temporel affiche
les millisecondes (`minutes:secondes:millisecondes`). Les formats courants MP4,
MOV, M4V, AVI, MKV et WebM sont proposés ; leur lecture dépend des codecs
reconnus par OpenCV.

À la première ouverture d’un dossier, Praaline parcourt les audios et crée
`praaline-corpus.csv` à sa racine. Les ouvertures suivantes réutilisent ce
catalogue pour éviter le parcours récursif ; **Actualiser** rescane le dossier
pour repérer les nouveaux fichiers et met à jour le CSV. Le catalogue contient
des chemins relatifs, les annotations associées et les états de correction :
vous pouvez le transmettre avec le corpus, en conservant la même structure de
dossiers. Les corrections restent aussi compatibles avec les anciens fichiers
`.praaline-corpus.json`.

Chaque enregistrement de **Correction…** archive l’état courant des fichiers TRS
et TextGrid associés dans `.praaline-history`, à l’intérieur du dossier du
corpus. Les états identiques ne sont pas dupliqués. **Historique…** affiche les
versions et permet de restaurer une ancienne ; l’état courant est conservé dans
l’historique avant la restauration. Les annotations sont archivées telles
qu’elles se trouvent sur le disque au moment de l’enregistrement de la
correction ; les modifications faites dans un autre outil doivent donc être
suivies d’un enregistrement de **Correction…** pour créer leur version.

L’écran de visualisation est consacré au signal acoustique. Les menus
**Fichier > Ouvrir un fichier audio…** et **Fichier > Ouvrir un TextGrid…**
permettent aussi de charger ces ressources séparément. Utilisez **Fermer les
annotations** pour masquer les tiers. Dans la visualisation, cochez ou décochez
la case à gauche du nom de chaque niveau pour afficher ou masquer ses
annotations. Les niveaux masqués se réduisent et les niveaux visibles
s’agrandissent pour faciliter la lecture ; le nom et la case de chaque niveau
restent accessibles. Chaque niveau visible a sa propre couleur, reprise sur son
nom, son fond léger et ses frontières d’intervalles.

L’onglet **Plugins** présente les enregistrements du corpus, les plugins
disponibles et les paramètres du plugin sélectionné. Choisissez un audio puis
**Montreal Forced Aligner (MFA)** ; si un fichier `.txt` ou `.lab` du même nom
existe à côté de l’audio, il est proposé en priorité ; sinon le fichier `.trs`
associé est proposé. Les fichiers `.trs` peuvent aussi être sélectionnés dans
le champ de transcription. Ses paramètres restent modifiables dans cet onglet.
En cas d’échec, un journal `*.mfa-error-*.log` est enregistré dans le dossier de
sortie. **MFA Dictionary Builder** utilise la transcription de l’enregistrement
sélectionné pour générer avec un modèle G2P les prononciations des mots absents,
puis les ajoute au dictionnaire MFA installé choisi. L’ajout au dictionnaire
nécessite une confirmation et le modèle G2P doit déjà être disponible dans MFA.
Chaque formulaire de plugin affiche une barre animée pendant son traitement ;
elle signale que le travail continue, sans estimer un pourcentage.
**Silence Detector** détecte les pauses
par fenêtres RMS de 10 ms, avec un seuil adaptatif au bruit de fond (limite par
défaut : -35 dB) et une durée minimale par défaut de 0,3 seconde. Il crée un
fichier `.trs` à côté de l’audio, avec les pauses marquées `#` et un locuteur
générique « Locuteur 1 ». Si le fichier TRS existe déjà, l’application demande
confirmation avant de le remplacer et archive les annotations précédentes dans
`.praaline-history`. Les plages hors pauses restent libres pour ajouter des
annotations. Le résultat est associé à l’enregistrement, chargé dans la
visualisation et affiché dès sa création si l’enregistrement est toujours
affiché ; les pauses peuvent alors être modifiées comme les autres annotations
TRS. La commande
**CV and Syllable Segmenter** nécessite un TextGrid associé à l’audio contenant
des niveaux d’intervalles `phone` et `token` ; les niveaux MFA `phones` et
`words` sont également reconnus. Il crée ou remplace les niveaux
`CV` (suites de consonnes/voyelles) et `syll` (syllabes déterminées par les
noyaux vocaliques et l’attaque maximale). Les niveaux d’entrée et de sortie,
l’inventaire des voyelles IPA et le nombre maximal de consonnes en attaque
(1 à 3) sont configurables. Avant l’écriture, le TextGrid existant est archivé
dans `.praaline-history` ; les résultats sont chargés dans la visualisation si
l’enregistrement est toujours affiché. La commande **Plugins > Ouvrir les plugins**
conduit à cet onglet.
Les TextGrid Praat au format long affichent les tiers d’intervalles ; la
sélection temporelle et le zoom permettent d’examiner l’audio. La forme d’onde
est graduée de −1 à 1 avec le zéro au centre. Faites glisser la souris sur le
signal pour sélectionner une plage, puis appuyez sur **Entrée** pour l’agrandir
à la largeur de la vue. Les boutons **+** et **−** règlent le
zoom ; **+** permet d’aller jusqu’à 100 fois l’échelle ajustée. Seule la partie
visible de la forme d’onde et du spectrogramme est calculée, ce qui réduit le
travail de rendu lors des forts grossissements. Le bouton **Ajuster** réaffiche
ensuite l’audio complet. Sur Mac, faites glisser deux doigts horizontalement
sur le trackpad pour déplacer le signal, les annotations et le spectrogramme ;
le clic droit-glissé et la barre de défilement horizontale restent également
disponibles. Le bouton **Lire la vue** lit la sélection lorsqu’il y en a une,
sinon la portion temporelle actuellement visible ; il devient **Arrêter** pendant
la lecture. Le spectrogramme utilise un rendu phonétique en niveaux de gris,
sur une plage fixe de 0 à 8 000 Hz en échelle linéaire, avec une fenêtre courte.
Les fréquences au-dessus de la fréquence de Nyquist de l’enregistrement restent
vides. Le bouton **Options spectrogramme…** permet de choisir la palette,
l’échelle, la taille et le recouvrement de la fenêtre, l’affichage des bins, la
normalisation, le gain, le seuil et la rotation des couleurs. Les cases
**Normalised**, **Autoscaling** et **Niveau de gris** contrôlent la normalisation
par colonne, l’adaptation à la zone visible et l’affichage monochrome ; les
réglages sont appliqués directement, sans bouton **Appliquer**. Le calcul du
spectrogramme se fait en arrière-plan et la forme d’onde est mise en cache pour
accélérer les redessinages. Le rendu utilise les réglages Praat de Praaline par
défaut, dont l’**Autoscaling** de la zone visible.
La case **Formants F1–F3** calcule les trajectoires avec l’analyse Burg de Praat
et les superpose au spectrogramme (F1 rouge, F2 vert, F3 bleu), sans modifier les
annotations.
Les outils **Sélectionner**, **Effacer**, **Déplacer barre** et
**Annoter** permettent aussi de corriger les TextGrid et les fichiers TRS.
Sélectionnez une annotation pour mettre en évidence sa plage. Dans un TRS, un
clic sur une plage non annotée sélectionne aussi l’intervalle vide correspondant,
entre les annotations ou entre une annotation et le début/la fin de l’audio ;
appuyez sur **Entrée** pour zoomer sur cette plage. **Effacer** vide le texte
d’une annotation sans supprimer ses frontières temporelles. **Supprimer barre**
retire une frontière TextGrid ou un point Sync interne au TRS et fusionne les
segments adjacents ; l’outil TRS est actif lorsqu’un tel point Sync existe.
**Ajouter barre** scinde un intervalle TextGrid, ou insère un point Sync dans
une annotation TRS ou une plage vide. **Annoter** permet de remplir une plage
vide TRS par un clic ou un glisser-déposer. **Link Tiers…** permet de
choisir les niveaux liés ; une action commencée sur l’un d’eux ajoute, déplace
ou supprime les frontières dans tout le groupe.
Le niveau cliqué sert de référence (phone/phoneme prévaut lorsqu’il est cliqué) ;
pour déplacer ou supprimer, la frontière la plus proche est ciblée dans chaque
autre niveau. Si un niveau ne permet pas l’opération, elle est annulée partout.
Un seul **Cmd+Z** annule l’action liée.
**Déplacer barre** permet de faire glisser une frontière TextGrid à
l’intérieur des intervalles voisins, ou une frontière TRS entre ses points Sync
voisins. Une limite de tour TRS est aussi déplaçable si le tour appartient à un
seul locuteur ; le texte reste conservé et aucun segment vide n’est créé.
Double-cliquez sur une annotation pour modifier son texte sans changer ses
frontières, y compris lorsque les outils **Annoter** ou **Déplacer barre** sont
actifs. Avec **Annoter**, un clic bref sur une annotation TRS la sélectionne ;
faites glisser depuis sa frontière pour la déplacer, ou dans une plage libre pour
créer une annotation. **Cmd+Z** sur macOS
(**Ctrl+Z** sous Windows/Linux) annule les dernières modifications d’annotation
dans le fichier ouvert, jusqu’à 20 actions. Sur un TextGrid, la
plage est découpée aux frontières
existantes et son texte est remplacé ; sur un TRS, un nouveau tour est ajouté
seulement dans une section existante et sans chevauchement avec un tour du même
locuteur. Chaque correction est enregistrée immédiatement. Pour une entrée de
corpus, l’état précédent est archivé avant la modification dans
`.praaline-history`. La touche **Espace**, quand le canevas de visualisation a le
focus, lance ou arrête la lecture de la vue. **Maj+←/→** passe à l’annotation
précédente ou suivante dans le même tier ; **Maj+↑/↓** passe au tier visible
précédent ou suivant et sélectionne l’annotation temporellement la plus proche.
La navigation ne boucle pas aux limites. L’application traite un audio à la fois.

## Tests

Les tests n’exécutent pas MFA et ne nécessitent pas de fichiers audio réels :

```sh
cd SpeechaRT
python3 -m unittest discover -s tests -v
```

Cette étape utilise NumPy et ne lance pas de lecture audio. NumPy, SoundFile et
SoundDevice sont requis pour l’application complète. La création d’un paquet
installable et la validation native de chaque système suivront séparément.

pour lire les vidéos il faut installer opencv-python-headless