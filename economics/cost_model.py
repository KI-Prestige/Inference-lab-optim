import argparse

def cost_per_million(hourly_cost, throughput, utilization=1.0):
    if hourly_cost < 0 or throughput <= 0 or not 0 < utilization <= 1:
        raise ValueError('Invalid cost, throughput or utilization')
    return hourly_cost * 1_000_000 / (3600 * throughput * utilization)

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--hourly-cost',type=float,required=True,help='Total cluster USD/hour'); p.add_argument('--throughput',type=float,required=True,help='Aggregate output tokens/sec while active'); p.add_argument('--utilization',type=float,default=1.0); a=p.parse_args()
    print(f'GPU-only cost: ${cost_per_million(a.hourly_cost,a.throughput,a.utilization):.4f}/million output tokens')
