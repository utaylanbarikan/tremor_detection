from itertools import combinations
from pathlib import Path

import obspy
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth

root = Path(__file__).resolve().parent.parent


def fetch_data(
    network="CN",
    stations="PGC,LZB,SNB,VGZ",
    channel="BHN,BHE,HHN,HHE",
    starttime_str="2018-05-15T00:00:00",
    duration_sec=3600 * 6,
    use_cache=True,
):
    mseed_path = root / "data/raw_stream.mseed"
    xml_path = root / "data/stations.xml"

    if use_cache and mseed_path.exists() and xml_path.exists():
        return obspy.read(mseed_path), obspy.read_inventory(xml_path)

    client = Client("EARTHSCOPE")
    t_start = obspy.UTCDateTime(starttime_str)
    t_end = t_start + duration_sec

    data_stream = client.get_waveforms(
        network=network,
        station=stations,
        channel=channel,
        location="*",
        starttime=t_start,
        endtime=t_end,
    )

    station_inventory = client.get_stations(
        network=network,
        station=stations,
        channel=channel,
        location="*",
        starttime=t_start,
        endtime=t_end,
        level="response",
    )

    gaps = data_stream.get_gaps()

    if len(gaps) > 0:
        data_stream.merge(method=1, fill_value=0)

    data_stream.write(root / "data/raw_stream.mseed", format="MSEED")
    station_inventory.write(root / "data/stations.xml", format="STATIONXML")

    return data_stream, station_inventory


def station_distance(inventory):
    coords = {}
    dist = {}

    for i in inventory:
        for k in i:
            coords[k.code] = (k.latitude, k.longitude)

    for sta_a, sta_b in combinations(sorted(coords.keys()), 2):
        lat_a, lon_a = coords[sta_a]
        lat_b, lon_b = coords[sta_b]

        dist[sta_a, sta_b], _, _ = gps2dist_azimuth(lat_a, lon_a, lat_b, lon_b)

    return dist
