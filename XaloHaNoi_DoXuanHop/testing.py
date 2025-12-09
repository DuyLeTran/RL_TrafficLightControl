import traci
from sumolib import checkBinary

config_file = 'SumoCfg/cross.sumocfg'
route_file = 'SumoCfg/train.rou.xml'
binary = checkBinary('sumo-gui')
step_length = 1
delay = 0
args = [binary, "-c", config_file, "--route-files", route_file, "--start", "--quit-on-end", "--step-length", str(step_length), "--delay", str(delay)]
args += [
    "--no-warnings",          # tắt warning
    "--no-step-log",          # tắt step-log
    "--no-duration-log",      # tắt Performance/Statistics summary
    "--verbose", "false",     # tắt verbose
    "--print-options", "false",  # không in danh sách Options set
]
traci.start(args)
    
while traci.simulation.getMinExpectedNumber() > 0:
    traci.simulationStep()
    traci.trafficlight.setPhase('C', 4)
    # print(traci.lane.getWaitingTime('Smp2_to_C_1'))
    # veh_ids = traci.lane.getLastStepVehicleIDs('Smp2_to_C_1')
    # try:
    #     print(traci.vehicle.getAccumulatedWaitingTime(veh_ids[0]), traci.lane.getWaitingTime('Smp2_to_C_1'))
    # except:
    #     pass
    # if traci.simulation.getTime() > 450:
    #     traci.trafficlight.setPhase('C', 0)
    #     try:
    #         print(traci.vehicle.getAccumulatedWaitingTime(veh_ids[0]), traci.lane.getWaitingTime('Smp2_to_C_1'))
    #     except:
    #         print(traci.lane.getWaitingTime('Smp2_to_C_1'),traci.lane.getWaitingTime('C_to_N_2'), )
print(traci.simulation.getTime())
traci.close()