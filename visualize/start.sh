#!/bin/sh
echo "[visualize] start usługi"

# Zadanie 6: sprawdzenie usługi train po nazwie z pliku compose
if getent hosts train; then
  echo "[visualize] OK: widzę usługę 'train' w sieci compose (adres wyżej)"
else
  echo "[visualize] BŁĄD: nie widzę usługi 'train'"
fi

# Drugi sposób: odczyt wspólnego pliku z wolumenu
echo "[visualize] czekam na /srv/results/wyniki.txt ..."
for i in $(seq 1 60); do
  if [ -f /srv/results/wyniki.txt ]; then
    echo "[visualize] OK: znaleziono wyniki.txt od usługi train:"
    cat /srv/results/wyniki.txt
    break
  fi
  sleep 1
done

echo "[visualize] serwer HTTP na porcie 8080"
exec python -m http.server 8080 --directory /srv/results
