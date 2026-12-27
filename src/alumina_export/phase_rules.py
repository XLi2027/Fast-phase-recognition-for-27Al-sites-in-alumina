"""Reference phases, coordination thresholds, and ellipse-based phase assignment."""

import numpy as np


alumina_data = {
    '6': [
        {'name': 'Alpha', 'Diso': 1, 'Cq': 0.05, 'Nq': 0.025, 'sigma_Diso': 14.75, 'sigma_Cq': 2.39, 'sigma_Nq': 0.025},
        {'name': 'Chi', 'Diso': 1, 'Cq': 0.7, 'Nq': 0.03, 'sigma_Diso': 11, 'sigma_Cq': 3.9, 'sigma_Nq': 0.3},
        {'name': 'Rho', 'Diso': 0.7, 'Cq': 0.5, 'Nq': 0.04, 'sigma_Diso': 9.8, 'sigma_Cq': 4.8, 'sigma_Nq': 0.6},
        {'name': 'Gamma', 'Diso': 4, 'Cq': 0.5, 'Nq': 0.03, 'sigma_Diso': 12, 'sigma_Cq': 5.1, 'sigma_Nq': 0.3},
        {'name': 'Delta', 'Diso': 0.8, 'Cq': 0.3, 'Nq': 0.03, 'sigma_Diso': 14.8, 'sigma_Cq': 3.9, 'sigma_Nq': 0.4},
        {'name': 'Eta', 'Diso': 2.3, 'Cq': 0.4, 'Nq': 0.04, 'sigma_Diso': 13.3, 'sigma_Cq': 3.4, 'sigma_Nq': 0.4},
        {'name': 'Kappa', 'Diso': 2.5, 'Cq': 0.9, 'Nq': 0.05, 'sigma_Diso': 2.5, 'sigma_Cq': 4.2, 'sigma_Nq': 0.3},
        {'name': 'Theta', 'Diso': 0.8, 'Cq': 0.5, 'Nq': 0.025, 'sigma_Diso': 10.65, 'sigma_Cq': 3.3, 'sigma_Nq': 0.025},
    ],

    '5': [
        {'name': 'Chi', 'Diso': 1.1, 'Cq': 0.25, 'Nq': 0.05, 'sigma_Diso': 38.5, 'sigma_Cq': 2.7, 'sigma_Nq': 0.3},
        {'name': 'Rho', 'Diso': 2, 'Cq': 0.7, 'Nq': 0.05, 'sigma_Diso': 34, 'sigma_Cq': 4.5, 'sigma_Nq': 0.6},
        {'name': 'Gamma', 'Diso': 2, 'Cq': 0.5, 'Nq': 0.02, 'sigma_Diso': 44, 'sigma_Cq': 3.55, 'sigma_Nq': 0.02}
    ],

    '4': [
        {'name': 'Chi', 'Diso': 0.7, 'Cq': 0.25, 'Nq': 0.05, 'sigma_Diso': 71.5, 'sigma_Cq': 5, 'sigma_Nq': 0.3},
        {'name': 'Rho', 'Diso': 0.7, 'Cq': 0.25, 'Nq': 0.033, 'sigma_Diso': 68, 'sigma_Cq': 5.6, 'sigma_Nq': 0.6},
        {'name': 'Gamma', 'Diso': 2.5, 'Cq': 0.6, 'Nq': 0.05, 'sigma_Diso': 71.5, 'sigma_Cq': 5.2, 'sigma_Nq': 0.19},
        {'name': 'Delta', 'Diso': 0.7, 'Cq': 0.25, 'Nq': 0.05, 'sigma_Diso': 78.5, 'sigma_Cq': 4.7, 'sigma_Nq': 0.7},
        {'name': 'Eta', 'Diso': 3, 'Cq': 0.8, 'Nq': 0.05, 'sigma_Diso': 74, 'sigma_Cq': 4.8, 'sigma_Nq': 0.7},
        {'name': 'Kappa', 'Diso': 0.7, 'Cq': 0.25, 'Nq': 0.07, 'sigma_Diso': 68.5, 'sigma_Cq': 5.67, 'sigma_Nq': 0.3},
        {'name': 'Theta', 'Diso': 0.7, 'Cq': 0.25, 'Nq': 0.05, 'sigma_Diso': 80, 'sigma_Cq': 6.4, 'sigma_Nq': 0.65}
    ]
}

alumina_data1 = {
    '6+0': [
        {'name': 'Alpha', 'Diso': 1, 'Cq': 0.05, 'Nq': 0.025, 'sigma_Diso': 14.75, 'sigma_Cq': 2.39, 'sigma_Nq': 0.025},
        {'name': 'Theta', 'Diso': 0.8, 'Cq': 0.5, 'Nq': 0.025, 'sigma_Diso': 10.65, 'sigma_Cq': 3.3, 'sigma_Nq': 0.025},
            ],

    '6+1': [
        {'name': 'Chi', 'Diso': 1, 'Cq': 0.7, 'Nq': 0.03, 'sigma_Diso': 11, 'sigma_Cq': 3.9, 'sigma_Nq': 0.3},
        {'name': 'Gamma', 'Diso': 4, 'Cq': 0.5, 'Nq': 0.03, 'sigma_Diso': 12, 'sigma_Cq': 5.1, 'sigma_Nq': 0.3},
        {'name': 'Kappa', 'Diso': 2.5, 'Cq': 0.9, 'Nq': 0.05, 'sigma_Diso': 2.5, 'sigma_Cq': 4.2, 'sigma_Nq': 0.3},
            ],

    '6+2':[
        {'name': 'Rho', 'Diso': 0.7, 'Cq': 0.5, 'Nq': 0.04, 'sigma_Diso': 9.8, 'sigma_Cq': 4.8, 'sigma_Nq': 0.6},
        {'name': 'Delta', 'Diso': 0.8, 'Cq': 0.3, 'Nq': 0.03, 'sigma_Diso': 14.8, 'sigma_Cq': 3.9, 'sigma_Nq': 0.4},
        {'name': 'Eta', 'Diso': 2.3, 'Cq': 0.4, 'Nq': 0.04, 'sigma_Diso': 13.3, 'sigma_Cq': 3.4, 'sigma_Nq': 0.4},
            ],

    '5+0': [
        {'name': 'Gamma', 'Diso': 2, 'Cq': 0.5, 'Nq': 0.02, 'sigma_Diso': 44, 'sigma_Cq': 3.55, 'sigma_Nq': 0.02}
            ],

    '5+1': [
        {'name': 'Chi', 'Diso': 1.1, 'Cq': 0.25, 'Nq': 0.05, 'sigma_Diso': 38.5, 'sigma_Cq': 2.7, 'sigma_Nq': 0.3},
            ],

    '5+2': [
        {'name': 'Rho', 'Diso': 2, 'Cq': 0.7, 'Nq': 0.05, 'sigma_Diso': 34, 'sigma_Cq': 4.5, 'sigma_Nq': 0.6},
            ],

    '4+0': [
        {'name': 'Gamma', 'Diso': 2.5, 'Cq': 0.6, 'Nq': 0.05, 'sigma_Diso': 71.5, 'sigma_Cq': 5.2, 'sigma_Nq': 0.19},
            ],

    '4+1': [
        {'name': 'Chi', 'Diso': 0.7, 'Cq': 0.25, 'Nq': 0.05, 'sigma_Diso': 71.5, 'sigma_Cq': 5, 'sigma_Nq': 0.3},
        {'name': 'Kappa', 'Diso': 0.7, 'Cq': 0.25, 'Nq': 0.07, 'sigma_Diso': 68.5, 'sigma_Cq': 5.67, 'sigma_Nq': 0.3},
            ],

    '4+2': [
        {'name': 'Rho', 'Diso': 0.7, 'Cq': 0.25, 'Nq': 0.033, 'sigma_Diso': 68, 'sigma_Cq': 5.6, 'sigma_Nq': 0.6},
        {'name': 'Delta', 'Diso': 0.7, 'Cq': 0.25, 'Nq': 0.05, 'sigma_Diso': 78.5, 'sigma_Cq': 4.7, 'sigma_Nq': 0.7},
        {'name': 'Eta', 'Diso': 3, 'Cq': 0.8, 'Nq': 0.05, 'sigma_Diso': 74, 'sigma_Cq': 4.8, 'sigma_Nq': 0.7},
        {'name': 'Theta', 'Diso': 0.7, 'Cq': 0.25, 'Nq': 0.05, 'sigma_Diso': 80, 'sigma_Cq': 6.4, 'sigma_Nq': 0.65}
            ]
}

COLOR_MAP = {
        "al6_alpha": "#E41A1C",
        "al6_chi": "#8DD3C7",
        "al6_rho":"#FB8072",
        "al6_gamma":"#BC80BD",
        "al6_delta":"#FDB462",
        "al6_eta":"#B3DE69",
        "al6_kappa":"#FCCDE5",
        "al6_theta":"#D9D9D9",

        "al5_chi":"#BEBADA",
        "al5_rho":"#377EB8",
        "al5_gamma":"#4DAF4A",

        "al4_chi":"#66C2A5",
        "al4_rho":"#FC8D62",
        "al4_gamma":"#8DA0CB",
        "al4_delta":"#E78AC3",
        "al4_eta":"#A6D854",
        "al4_kappa":"#FFD92F",
        "al4_theta":"#E5C494",

        "Al_other": "gray",
        "Al_other2": "black",
        "O": "lightgray",
    }

RADIUS_MAP = {
        "al6_alpha": 0.6,
        "al6_chi": 0.6,
        "al6_rho": 0.6,
        "al6_gamma": 0.6,
        "al6_delta": 0.6,
        "al6_eta": 0.6,
        "al6_kappa": 0.6,
        "al6_theta": 0.6,

        "al5_chi": 0.6,
        "al5_rho": 0.6,
        "al5_gamma": 0.6,

        "al4_chi": 0.6,
        "al4_rho": 0.6,
        "al4_gamma": 0.6,
        "al4_delta": 0.6,
        "al4_eta": 0.6,
        "al4_kappa": 0.6,
        "al4_theta": 0.6,

        "Al_other":  0.6,
        "Al_other2": 0.6,
        "O": 0.35,
    }

def proj_xy(x, y, e):
    return ((x - e['sigma_Diso']) / e['Diso'])**2 + ((y - e['sigma_Cq']) / e['Cq'])**2

def coordination_value(point_x, num_count=0, coord_type=None):
    for value1 in alumina_data.values():
        if point_x <= -10:
            coord_type = 0
            break
        else:
            num_count += 1
            if num_count == 1 and point_x >= 23.0:
                continue
            elif num_count == 2 and point_x >= 55.0:
                continue
            elif num_count == 3 and point_x >= 100.0:
                coord_type = 0
                break
            else:
                coord_type = 7-num_count
                break
    return coord_type


def identify_2d(x, y, coord_type, eta_flag, n):
    result = {"XY": []}

    if coord_type != 0:
        if coord_type == 6 and eta_flag==0:
            ref_value1 = 3
            ref_value2 = -1.8

            ref_value3 = 1
            ref_value4 = 1
            x_01 = (x+ref_value1)/ref_value3
            y_01 = (y+ref_value2)/ref_value4
            point = np.array([x_01, y_01])
            best_p = None
            best_d = np.inf
            best_pt = None
            for phase_data in alumina_data1[f"{coord_type}+{eta_flag}"]:
                t = np.linspace(0, 2*np.pi, n, endpoint=False)
                xs = (phase_data["sigma_Diso"] + phase_data["Diso"] * np.cos(t))/ref_value3
                ys = (phase_data["sigma_Cq"] + phase_data["Cq"] * np.sin(t))/ref_value4
                pts = np.column_stack([xs, ys])
                dists = np.linalg.norm(pts - point, axis=1)
                j = np.argmin(dists)
                if dists[j] < best_d:
                    best_d = dists[j]
                    best_p = phase_data["name"]
                    best_pt = pts[j]
            result["XY"] = [best_p]

        elif coord_type == 6 and eta_flag==1:
            ref_value1 = 3
            ref_value2 = 0
            ref_value3 = 1
            ref_value4 = 1
            x_01 = (x+ref_value1)/ref_value3
            y_01 = (y+ref_value2)/ref_value4
            point = np.array([x_01, y_01])
            best_p = None
            best_d = np.inf
            best_pt = None
            for phase_data in alumina_data1[f"{coord_type}+{eta_flag}"]:
                t = np.linspace(0, 2*np.pi, n, endpoint=False)
                xs = (phase_data["sigma_Diso"] + phase_data["Diso"] * np.cos(t))/ref_value3
                ys = (phase_data["sigma_Cq"] + phase_data["Cq"] * np.sin(t))/ref_value4
                pts = np.column_stack([xs, ys])
                dists = np.linalg.norm(pts - point, axis=1)
                j = np.argmin(dists)
                if dists[j] < best_d:
                    best_d = dists[j]
                    best_p = phase_data["name"]
                    best_pt = pts[j]
            result["XY"] = [best_p]

        elif coord_type == 6 and eta_flag==2:
            ref_value1 = 2.5
            ref_value2 = 0
            ref_value3 = 1
            ref_value4 = 1
            x_01 = (x+ref_value1)/ref_value3
            y_01 = (y+ref_value2)/ref_value4
            point = np.array([x_01, y_01])
            best_p = None
            best_d = np.inf
            best_pt = None
            for phase_data in alumina_data1[f"{coord_type}+{eta_flag}"]:
                t = np.linspace(0, 2*np.pi, n, endpoint=False)
                xs = (phase_data["sigma_Diso"] + phase_data["Diso"] * np.cos(t))/ref_value3
                ys = (phase_data["sigma_Cq"] + phase_data["Cq"] * np.sin(t))/ref_value4
                pts = np.column_stack([xs, ys])
                dists = np.linalg.norm(pts - point, axis=1)
                j = np.argmin(dists)
                if dists[j] < best_d:
                    best_d = dists[j]
                    best_p = phase_data["name"]
                    best_pt = pts[j]
            result["XY"] = [best_p]

        elif coord_type == 5 and eta_flag==0:
            ref_value1 = 0
            ref_value2 = 0
            ref_value3 = 1
            ref_value4 = 1
            x_01 = (x + ref_value1) / ref_value3
            y_01 = (y + ref_value2) / ref_value4
            point = np.array([x_01, y_01])
            best_p = None
            best_d = np.inf
            best_pt = None
            for phase_data in alumina_data1[f"{coord_type}+{eta_flag}"]:
                t = np.linspace(0, 2*np.pi, n, endpoint=False)
                xs = (phase_data["sigma_Diso"] + phase_data["Diso"] * np.cos(t))/ref_value3
                ys = (phase_data["sigma_Cq"] + phase_data["Cq"] * np.sin(t))/ref_value4
                pts = np.column_stack([xs, ys])
                dists = np.linalg.norm(pts - point, axis=1)
                j = np.argmin(dists)
                if dists[j] < best_d:
                    best_d = dists[j]
                    best_p = phase_data["name"]
                    best_pt = pts[j]
            result["XY"] = [best_p]

        elif coord_type == 5 and eta_flag==1:
            ref_value1 = 0
            ref_value2 = 0
            ref_value3 = 1
            ref_value4 = 1
            x_01 = (x + ref_value1) / ref_value3
            y_01 = (y + ref_value2) / ref_value4
            point = np.array([x_01, y_01])
            best_p = None
            best_d = np.inf
            best_pt = None
            for phase_data in alumina_data1[f"{coord_type}+{eta_flag}"]:
                t = np.linspace(0, 2*np.pi, n, endpoint=False)
                xs = (phase_data["sigma_Diso"] + phase_data["Diso"] * np.cos(t))/ref_value3
                ys = (phase_data["sigma_Cq"] + phase_data["Cq"] * np.sin(t))/ref_value4
                pts = np.column_stack([xs, ys])
                dists = np.linalg.norm(pts - point, axis=1)
                j = np.argmin(dists)
                if dists[j] < best_d:
                    best_d = dists[j]
                    best_p = phase_data["name"]
                    best_pt = pts[j]
            result["XY"] = [best_p]

        elif coord_type == 5 and eta_flag==2:
            ref_value1 = 0
            ref_value2 = 0
            ref_value3 = 1
            ref_value4 = 1
            x_01 = (x + ref_value1) / ref_value3
            y_01 = (y + ref_value2) / ref_value4
            point = np.array([x_01, y_01])
            best_p = None
            best_d = np.inf
            best_pt = None
            for phase_data in alumina_data1[f"{coord_type}+{eta_flag}"]:
                t = np.linspace(0, 2*np.pi, n, endpoint=False)
                xs = (phase_data["sigma_Diso"] + phase_data["Diso"] * np.cos(t))/ref_value3
                ys = (phase_data["sigma_Cq"] + phase_data["Cq"] * np.sin(t))/ref_value4
                pts = np.column_stack([xs, ys])
                dists = np.linalg.norm(pts - point, axis=1)
                j = np.argmin(dists)
                if dists[j] < best_d:
                    best_d = dists[j]
                    best_p = phase_data["name"]
                    best_pt = pts[j]
            result["XY"] = [best_p]

        elif coord_type == 4 and eta_flag==0:
            ref_value1 = 0
            ref_value2 = 0
            ref_value3 = 1
            ref_value4 = 1
            x_01 = (x + ref_value1) / ref_value3
            y_01 = (y + ref_value2) / ref_value4
            point = np.array([x_01, y_01])
            best_p = None
            best_d = np.inf
            best_pt = None
            for phase_data in alumina_data1[f"{coord_type}+{eta_flag}"]:
                t = np.linspace(0, 2*np.pi, n, endpoint=False)
                xs = (phase_data["sigma_Diso"] + phase_data["Diso"] * np.cos(t))/ref_value3
                ys = (phase_data["sigma_Cq"] + phase_data["Cq"] * np.sin(t))/ref_value4
                pts = np.column_stack([xs, ys])
                dists = np.linalg.norm(pts - point, axis=1)
                j = np.argmin(dists)
                if dists[j] < best_d:
                    best_d = dists[j]
                    best_p = phase_data["name"]
                    best_pt = pts[j]
            result["XY"] = [best_p]

        elif coord_type == 4 and eta_flag==1:
            ref_value1 = 0
            ref_value2 = 0
            ref_value3 = 1
            ref_value4 = 1
            x_01 = (x + ref_value1) / ref_value3
            y_01 = (y + ref_value2) / ref_value4
            point = np.array([x_01, y_01])
            best_p = None
            best_d = np.inf
            best_pt = None
            for phase_data in alumina_data1[f"{coord_type}+{eta_flag}"]:
                t = np.linspace(0, 2*np.pi, n, endpoint=False)
                xs = (phase_data["sigma_Diso"] + phase_data["Diso"] * np.cos(t))/ref_value3
                ys = (phase_data["sigma_Cq"] + phase_data["Cq"] * np.sin(t))/ref_value4
                pts = np.column_stack([xs, ys])
                dists = np.linalg.norm(pts - point, axis=1)
                j = np.argmin(dists)
                if dists[j] < best_d:
                    best_d = dists[j]
                    best_p = phase_data["name"]
                    best_pt = pts[j]
            result["XY"] = [best_p]

        elif coord_type == 4 and eta_flag==2:
            ref_value1 = 0
            ref_value2 = 0
            ref_value3 = 1
            ref_value4 = 1
            x_01 = (x + ref_value1) / ref_value3
            y_01 = (y + ref_value2) / ref_value4
            point = np.array([x_01, y_01])
            best_p = None
            best_d = np.inf
            best_pt = None
            for phase_data in alumina_data1[f"{coord_type}+{eta_flag}"]:
                t = np.linspace(0, 2*np.pi, n, endpoint=False)
                xs = (phase_data["sigma_Diso"] + phase_data["Diso"] * np.cos(t))/ref_value3
                ys = (phase_data["sigma_Cq"] + phase_data["Cq"] * np.sin(t))/ref_value4
                pts = np.column_stack([xs, ys])
                dists = np.linalg.norm(pts - point, axis=1)
                j = np.argmin(dists)
                if dists[j] < best_d:
                    best_d = dists[j]
                    best_p = phase_data["name"]
                    best_pt = pts[j]
            result["XY"] = [best_p]


        else:
            raise ValueError("coord_type_wrong")

    else:
        result["XY"] = []

    return result
