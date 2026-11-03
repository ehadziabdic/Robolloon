# Balloon robot: CoppeliaSim + Python

Program koristi sliku kamere za detekciju crvenih balona, racuna uglove dva
zgloba, prikazuje virtualni laserski zrak i simulira nestajanje pogodjenog
balona. Nije upravljacki program za fizicki laser.

## Pokretanje na Windowsu

1. Raspakuj ZIP u jedan folder.
2. U CoppeliaSimu otvori svoju scenu `balloon_robot.ttt`, sacuvaj je i pritisni
   **Stop**. Ostavi CoppeliaSim otvoren. Python sam pokrece simulaciju.
3. U raspakovanom folderu otvori terminal: klikni adresnu traku File Explorera,
   upisi `cmd`, pa Enter.
4. Jednom instaliraj biblioteke:

```bat
py -m pip install -r requirements.txt
```

5. Pokreni:

```bat
py balloon_robot.py
```

Ako komanda `py` ne postoji, koristi `python` umjesto `py` u obje komande.
Potreban je Python 3.10 ili noviji i CoppeliaSim s ukljucenim **ZMQ remote API**
dodatkom. Default port je 23000; drugi port mozes zadati sa `--port`.

Nista ne lijepis u CoppeliaSimov editor skripti. Python radi kao zaseban program.

## Kontrole

- **Space**: pauza/nastavak, dok je OpenCV prozor aktivan.
- **R**: vrati balone i uglove na nulu, pa ponovi pokusaj.
- **Q / Esc / zatvaranje OpenCV prozora**: zavrsi program i vrati scenu.
- **Ctrl+C** u terminalu: prekini i pokusaj vratiti scenu.

Zeleni krug oznacava detekciju, zuti krug odabranu metu, a plavi kriz mjesto
presjeka trenutnog laserskog pravca s poznatom ravni balona. Crvena linija se
prikazuje u glavnom 3D prikazu CoppeliaSima. Nakon treceg pogotka program ostaje
otvoren: koristi R za novu rundu ili Q za izlaz.

## Potrebna scena

Ne kreira se nova scena niti se mijenjaju nazivi ili hijerarhija. Koristi se
postojeca korisnikova scena i ovi tacni objekti:

| Objekat | Roditelj |
|---|---|
| `base` | World |
| `pan` | `base` |
| `holder` | `pan` |
| `tilt` | `holder` |
| `laserBody` | `tilt` |
| `laserTip` | `laserBody` |
| `visionSensor` | World |
| `balloon1`, `balloon2`, `balloon3` | World |

Oba zgloba su **Kinematic**. Pri uglovima zglobova nula, vrijednosti relativno
prema World su:

| Objekat | Pozicija [m] | Alpha, Beta, Gamma [deg] |
|---|---|---|
| `base` | 0, 0, 0.025 | 0, 0, 0 |
| `pan` | 0, 0, 0.05 | 0, 0, 0 |
| `holder` | 0, 0, 0.125 | 0, 0, 0 |
| `tilt` | 0, 0, 0.20 | 90, 0, 0 |
| `laserBody` | 0.10, 0, 0.20 | 0, 0, 0 |
| `laserTip` | 0.20, 0, 0.20 | 0, 90, 0 |
| `visionSensor` | -0.30, 0, 0.40 | 90, 90, 0 |
| `balloon1` | 1.00, -0.25, 0.30 | bilo koja |
| `balloon2` | 1.00, 0.00, 0.45 | bilo koja |
| `balloon3` | 1.00, 0.25, 0.60 | bilo koja |

Ekvivalentni Eulerovi uglovi kamere su u redu: program cita njenu stvarnu matricu.
Baloni su jarkocrvene sfere precnika 0.12 m; nisu dinamicni niti respondable.
`holder` ima dimenzije 0.06 x 0.06 x 0.15 m.
Kamera je perspektivna, 640 x 480, perspektivni ugao 60 deg, near/far 0.01/5 m,
RGB ukljucen i External input iskljucen. Explicit handling moze ostati iskljucen:
program prije citanja slike dodatno osvjezi senzor.

## Princip rada i ogranicenja

- Detektor koristi HSV segmentaciju crvene boje, morfologiju i centre kontura.
- Odabire najljeviju vidljivu metu i prati njen centar kroz naredne slike.
- Poznata je ravan **X = 1 m** u kojoj se nalaze centri svih balona. Piksel se
  pretvara u 3D zrak iz kamere; presjek tog zraka i ravni daje procijenjenu metu.
- Ako promijenis X svih centara, pokreni npr. `py balloon_robot.py --plane-x 1.5`.
  Baloni razlicitih dubina zahtijevaju procjenu dubine i nisu pokriveni ovom verzijom.
- Inverzna kinematika vazi za pan/tilt raspored iz blueprinta; program provjerava
  ose i koristi stvarne nulte transformacije robota.
- Zglobovi se pomjeraju ogranicenom brzinom 35 deg/s. Ovo je kinematicki demo:
  ne simulira moment, masu, zazor i dinamiku pravih servomotora.
- Tek nakon ciljanja poseban evaluator cita transformacije i dimenzije balona
  i provjerava presjek zraka s njihovim sfernim/ellipsoidnim geometrijama.
  Te informacije ne ulaze u detektor, izbor mete ili racunanje uglova.
- Pogodjeni balon privremeno se pomjera ispod poda. Na R i pri urednom izlazu
  vracaju se baloni; pri izlazu se vracaju i prvobitni uglovi zglobova.
- Evaluator je namijenjen ovim nepreklopljenim sferama, bez prepreka izmedju
  robota i balona. Ne provjerava zaklanjanje zraka drugim predmetima.
- Ako silom ugasis Python ili izgubi se veza, pritisni Stop i po potrebi ponovo
  otvori ranije sacuvanu scenu. Program ne sprema scenu na disk.

## Ako nesto ne radi

| Poruka / simptom | Provjera |
|---|---|
| Nema odgovora iz CoppeliaSima | CoppeliaSim je otvoren, ZMQ remote API dodatak aktivan, port 23000. |
| Prvo pritisni STOP | Zaustavi simulaciju u CoppeliaSimu prije pokretanja Pythona. |
| Nedostaje objekat | Provjeri velika/mala slova i roditelje u hijerarhiji. |
| Ose odstupaju od blueprinta | Provjeri nulte uglove, tilt Alpha=90 i laserTip Beta=90 u World okviru. |
| Nema crvenih balona | Provjeri RGB, boju, osvjetljenje i pogled kamere. |
| Ponavljani promasaji | Provjeri X centara balona, geometriju i orijentaciju laserTipa. |
| OpenCV nema GUI podrsku | Instaliraj `opencv-python`, a ne samo `opencv-python-headless`. |

## Provjera ovog paketa

Automatski testovi pokrivaju male crvene mete s tamnim natpisima, geometriju
projekcije, ciljanje iz rotiranog koordinatnog sistema i simulirani ciklus
detekcija -> pomjeranje -> presjek -> pogodak za sva tri balona. Pri izradi je
dodatno provjerena detekcija sva tri balona na korisnikovoj prilozenoj slici.
Automatski testovi koriste simulirani API i sintetske slike; paket nije pokrenut
u korisnikovom stvarnom CoppeliaSimu.

Za pokretanje testova iz ovog foldera:

```bat
py -m unittest -v test_balloon_robot.py
```

## Sluzbena dokumentacija

- https://manual.coppeliarobotics.com/en/zmqRemoteApiOverview.htm
- https://github.com/CoppeliaRobotics/zmqRemoteApi/blob/master/clients/python/opencv.py
- https://manual.coppeliarobotics.com/en/eulerAngles.htm
- https://manual.coppeliarobotics.com/en/visionSensorPropertiesDialog.htm
