use cfd::{Diffusion1d, LinearConvection1d, NonLinearConvection1d};

fn main() {
    let nx = 41;
    let width = 2.0;
    //let c = 1.0;
    let nu = 0.3;
    let one_range = (0.5, 1.0);
    //let mut system = LinearConvection1d::new(nx, width, c, one_range);
    let mut system = Diffusion1d::new(nx, width, nu, one_range);

    let timesteps = 25;
    system.simulate(timesteps);
    println!("{:?}", system.state);
}
