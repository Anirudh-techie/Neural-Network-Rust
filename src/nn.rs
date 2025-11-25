use std::{
    io::{self, Write},
    time::{Duration, Instant},
};

use itertools::Itertools;
use rand::thread_rng;
use rand_distr::{Distribution, Normal}; // 0.9.0

pub struct Network {
    input_layer: Layer,
    hidden_layers: Vec<Layer>,
    output_layer: Layer,
}
pub enum LayerLearnArgs<'a> {
    Output(&'a Vec<f64>, f64),
    Hidden(&'a Layer, f64),
    Input(&'a Layer, f64),
}
pub struct NetworkParams {
    pub input_size: i32,
    pub output_size: i32,
    pub hidden_layers: Vec<i32>,
}
#[derive(Debug)]
pub struct Data {
    pub input: Vec<f64>,
    pub expected: Vec<f64>,
}

pub struct TimeLog {
    pub time: Instant,
    pub data: i32,
}
impl TimeLog {
    pub fn get_time_per_data(&self, prev: &Self) -> Duration {
        let dur = self.time - prev.time;
        println!("t - {}, {}", dur.as_millis(), self.data - prev.data);
        Duration::from_nanos(
            ((dur.as_millis() as f64 / (self.data - prev.data) as f64) * 1_000_000.) as u64,
        )
    }
}
pub struct FitArgs<'a> {
    pub ds: &'a Vec<Data>,
    pub lr: f64,
    pub epochs: i32,
}

impl Network {
    pub fn new(args: NetworkParams) -> Network {
        let output_layer = Layer::new(&args.output_size, &0);

        let mut h_iter_layers = args.hidden_layers.to_owned();
        h_iter_layers.push(output_layer.size);
        let hidden_layers = h_iter_layers
            .into_iter()
            .tuple_windows()
            .map(|(size, n_layer_size)| Layer::new(&size, &n_layer_size))
            .collect();

        let size;
        if &args.hidden_layers.len() > &0 {
            size = &args.hidden_layers[0]
        } else {
            size = &args.output_size
        }
        let input_layer = Layer::new(&args.input_size, &size);

        Network {
            input_layer,
            hidden_layers,
            output_layer,
        }
    }

    pub fn fit(&mut self, args: FitArgs) {
        let total_ds = args.ds.len();
        let mut t1 = TimeLog {
            data: 0,
            time: Instant::now(),
        };

        for e in 0..args.epochs {
            for (i, d) in (&args.ds).iter().enumerate() {
                self.run(&d.input);

                self.output_layer
                    .learn(LayerLearnArgs::Output(&d.expected, args.lr));
                for i in (0..self.hidden_layers.len()).rev() {
                    if i == self.hidden_layers.len() - 1 {
                        self.hidden_layers[i]
                            .learn(LayerLearnArgs::Hidden(&self.output_layer, args.lr))
                    } else {
                        let (split, split_next) = self.hidden_layers.split_at_mut(i + 1);
                        split[i].learn(LayerLearnArgs::Hidden(&split_next[0], args.lr));
                    }
                }

                if self.hidden_layers.len() > 0 {
                    self.input_layer
                        .learn(LayerLearnArgs::Input(&self.hidden_layers[0], args.lr))
                } else {
                    self.input_layer
                        .learn(LayerLearnArgs::Input(&self.output_layer, args.lr))
                }
                let di = i + 1;
                let loss = Utils::calc_los(&self.output_layer.output, &d.expected);

                if (i - 1) % 1000 == 0 {
                    let t2 = TimeLog {
                        data: i as i32,
                        time: Instant::now(),
                    };

                    let time_per_data = t2.time - t1.time;
                    let epochs_left = args.epochs - (e + 1);
                    let datas_left = (total_ds - (i + 1)) as i32;

                    let total_datas_left = datas_left + (epochs_left * total_ds as i32);

                    let eta_millis = time_per_data.as_millis() as i32 * total_datas_left / 1000;
                    let eta = Self::millis_to_string(eta_millis);

                    t1 = t2;
                    print!("{esc}[2J{esc}[2;5H", esc = 27 as char);
                    println!(
                        "Epoch - {}, Dataset - {di}/{total_ds}, Loss - {loss:.5}, ETA - {}",
                        e + 1,
                        eta
                    );
                    io::stdout().flush().unwrap();
                }
            }
        }
        println!("\n im done lol")
    }

    pub fn test(&mut self, ds: &Vec<Data>) {
        let total_ds = ds.len();
        let mut correct = 0;
        let mut loss = 0.;
        let mut t1 = TimeLog {
            data: 0,
            time: Instant::now(),
        };

        for (i, d) in (&ds).iter().enumerate() {
            let out = self.run(&d.input);

            let di = i + 1;
            let _loss = Utils::calc_los(out, &d.expected);
            
            let chosen_label = out.iter().enumerate().max_by(|(_,a),(_,b)|a.total_cmp(b)).map(|(i,_)|i).unwrap();
            
            let expected_label = d.expected.iter().position(|x|(*x as usize) == 1).unwrap();
            if chosen_label == expected_label{
               correct += 1;
            }
            if _loss.is_finite(){
               loss+=_loss
            }else if _loss.is_infinite(){
               loss+=1.;
            }
            if (i - 1) % 1000 == 0 {
                let t2 = TimeLog {
                    data: i as i32,
                    time: Instant::now(),
                };

                let time_per_data = t2.time - t1.time;
                let datas_left = (total_ds - (i + 1)) as i32;

                let eta_millis = time_per_data.as_millis() as i32 * datas_left / 1000;
                let eta = Self::millis_to_string(eta_millis);

                t1 = t2;

                let acc = correct as f64 / (i+1) as f64;

                print!("{esc}[2J{esc}[2;5H", esc = 27 as char);
                println!(
                    "Dataset - {di}/{total_ds}, Acc - {}, Loss - {loss:.5}, ETA - {}",acc,eta
                );
                io::stdout().flush().unwrap();
            }
        }
        print!("{esc}[2J{esc}[2;10H", esc = 27 as char);
        println!("\nREPORT");
        let acc = (correct as f64 / total_ds as f64) * 100.;
        println!("Acc - {:.3}, Loss - {:.5}, Correct - {}/{}",acc,loss / total_ds as f64,correct,total_ds);
    }

    pub fn millis_to_string(millis: i32) -> String {
        let mut seconds = millis / 1000;
        let millis = seconds % 1000;
        let mut minutes = seconds / 60;
        seconds %= 60;
        let mut hours = minutes / 60;
        minutes %= 60;
        let days = hours / 24;
        hours %= 24;

        return format!(
            "{}d:{}h:{}m:{}s:{}ms",
            days, hours, minutes, seconds, millis
        )
        .to_string();
    }
    pub fn run(&mut self, inputs: &Vec<f64>) -> &Vec<f64> {
        self.input_layer.input(inputs);

        for i in 0..self.hidden_layers.len() {
            let prev_layer;
            let (split_prev, split) = self.hidden_layers.split_at_mut(i);
            if i == 0 {
                prev_layer = &self.input_layer;
            } else {
                prev_layer = &split_prev[i - 1];
            }
            let layer = &mut split[0];
            layer.run(prev_layer);
        }

        let last_h_layer = &self.hidden_layers[self.hidden_layers.len() - 1];
        let out = &self.output_layer.outrun(last_h_layer).output;
        out
    }
}

pub struct Layer {
    pub biases: Vec<f64>,
    pub weights: Vec<Vec<f64>>,
    pub size: i32,
    output: Vec<f64>,
    d_output: Vec<f64>,
    back_cache: Vec<f64>,
}

impl Layer {
    pub fn new(size: &i32, n_layer_size: &i32) -> Layer {
        let mut rng = thread_rng();
        let normal = Normal::new(0., (2.0 / *size as f64).sqrt()).unwrap();
        let owned_size = size.to_owned();
        let biases = std::iter::repeat(0.).take(owned_size as usize).collect();
        let output = std::iter::repeat(0.).take(owned_size as usize).collect();
        let d_output = std::iter::repeat(0.).take(owned_size as usize).collect();
        let back_cache = std::iter::repeat(0.).take(owned_size as usize).collect();

        let weights = (0..owned_size)
            .map(|_| {
                (0..n_layer_size.to_owned())
                    .map(|_| normal.sample(&mut rng))
                    .collect()
            })
            .collect();

        Layer {
            size: owned_size,
            biases,
            weights,
            output,
            d_output,
            back_cache,
        }
    }

    pub fn run(&mut self, prev_layer: &Layer) -> &Layer {
        for x in 0..self.size as usize {
            let mut sum = self.biases[x];

            for y in 0..prev_layer.size as usize {
                sum += prev_layer.weights[y][x] * prev_layer.output[y];
            }

            self.output[x] = Utils::sigmoid(sum);
            self.d_output[x] = Utils::d_sigmoid(sum);
        }

        self
    }
    pub fn outrun(&mut self, prev_layer: &Layer) -> &Layer {
        let mut softmax_vec: Vec<f64> = vec![];
        for x in 0..self.size as usize {
            let mut sum = self.biases[x];

            for y in 0..prev_layer.size as usize {
                sum += prev_layer.weights[y][x] * prev_layer.output[y];
            }
            softmax_vec.push(sum);
        }
        self.output = Utils::softmax(&softmax_vec);
        self
    }
    pub fn input(&mut self, inputs: &Vec<f64>) -> &Layer {
        self.output = inputs.to_owned();
        self
    }

    pub fn learn(&mut self, args: LayerLearnArgs) {
        match args {
            LayerLearnArgs::Output(expected, lr) => {
                for x in 0..self.size as usize {
                    self.back_cache[x] = Utils::d_error_softmax(self.output[x], expected[x]);
                    self.biases[x] -= self.back_cache[x] * lr;
                }
            }
            LayerLearnArgs::Hidden(next_layer, lr) => {
                for x in 0..self.size as usize {
                    let mut sum = 0.;
                    for y in 0..next_layer.size as usize {
                        sum += self.d_output[x] * self.weights[x][y] * next_layer.back_cache[y];
                        self.weights[x][y] -= next_layer.back_cache[y] * self.output[x] * lr;
                    }
                    self.back_cache[x] = sum;
                    self.biases[x] -= sum * lr;
                }
            }
            LayerLearnArgs::Input(next_layer, lr) => {
                for x in 0..self.size as usize {
                    for y in 0..next_layer.size as usize {
                        self.weights[x][y] -= next_layer.back_cache[y] * self.output[x] * lr;
                    }
                }
            }
        }
    }
}

pub struct Utils;
impl Utils {
    pub fn sigmoid(x: f64) -> f64 {
        1. / (1. + (-x).exp())
    }

    pub fn d_sigmoid(x: f64) -> f64 {
        Self::sigmoid(x) * Self::sigmoid(1. - x)
    }
    pub fn d_error_sigmoid(o: f64, t: f64) -> f64 {
        o - t
    }
    pub fn error(x: &f64, y: &f64) -> f64 {
        //(x - y).pow(2)

        -(y * x.log2()) - ((1. - y) * (1. - x).log2())
    }

    pub fn calc_los(xs: &Vec<f64>, ys: &Vec<f64>) -> f64 {
        xs.iter()
            .enumerate()
            .map(|(i, x)| Self::error(x, &ys[i]))
            .fold(0., |acc, e| acc + (e))
            / 10.
    }

    pub fn relu(x: f64) -> f64 {
        x.max(0.)
    }

    pub fn d_relu(x: f64) -> f64 {
        if x < 0. {
            0.
        } else if x > 0. {
            1.
        } else {
            0.
        }
    }

    pub fn softmax(ys: &Vec<f64>) -> Vec<f64> {
        let max = ys.iter().fold(0., |acc: f64, x: &f64| acc.max(*x));
        let sum: f64 = ys.iter().map(|x| (x - max).exp()).sum();

        ys.iter().map(|y| (y - max).exp() / sum).collect()
    }

    pub fn d_error_softmax(o: f64, t: f64) -> f64 {
        o - t
    }
}
